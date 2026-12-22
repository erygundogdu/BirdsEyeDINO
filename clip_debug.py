"""Compare OpenAI CLIP and two RemoteCLIP checkpoints on the same 15 crops."""
import argparse
import csv
import gc
import random
from pathlib import Path

import cv2
import open_clip
import torch
from huggingface_hub import hf_hub_download
from matplotlib.figure import Figure
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from core.dataset import read_image
from core.project import from_yolo
from core.ship_vlm import clip_crop, unit

PROMPTS = {
    "Military": "a satellite image of a military warship with a grey hull and naval superstructure",
    "Civil": "a satellite image of a civilian yacht, fishing boat or small passenger boat",
    "Cargo": "a satellite image of a long cargo ship with containers, cargo holds or tanker decks",
}
DATA = Path(__file__).resolve().parent.parent / "Ship_3Class_Training"
OUT = DATA / "clip_debug" / "model_comparison"
MODEL = "openai/clip-vit-base-patch32"
REMOTE_MODELS = ("ViT-B-32", "ViT-L-14")
SEED = 42


def sample_boxes():
    # Use named ShipRS labels so we don't evaluate CLIP against its own predictions.
    with (DATA / "review/reference.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train" and r["source"] == "named"]
    random.Random(SEED).shuffle(rows)
    seen = set()
    for c, name in enumerate(PROMPTS):
        count = 0
        for row in rows:
            key, index = Path(row["key"]), int(row["row"])
            if key in seen or int(row["class_id"]) != c:
                continue
            labels = (DATA / "labels" / key.with_suffix(".txt")).read_text().splitlines()
            if index >= len(labels) or int(labels[index].split()[0]) != c:
                continue
            image = read_image(DATA / "images" / key)
            box = from_yolo(tuple(map(float, labels[index].split()[1:])), *image.shape[1::-1])
            seen.add(key)
            count += 1
            yield name, key.as_posix(), index, Image.fromarray(clip_crop(image, box))
            if count == 5:
                break
        if count != 5:
            raise ValueError(f"Not enough distinct images for {name}")


def openai_scores(crops):
    model = CLIPModel.from_pretrained(MODEL).eval()
    tokenizer = CLIPTokenizer.from_pretrained(MODEL)
    tokens = tokenizer(list(PROMPTS.values()), padding=True, return_tensors="pt")
    pixels = CLIPImageProcessor()(images=crops, return_tensors="pt")
    text = unit(model.get_text_features(**tokens))
    images = unit(model.get_image_features(**pixels))
    return (images @ text.T).numpy()


def remote_scores(crops, arch):
    path = hf_hub_download("chendelong/RemoteCLIP", f"RemoteCLIP-{arch}.pt")
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=path, device="cpu")
    model.eval()
    tokens = open_clip.get_tokenizer(arch)(list(PROMPTS.values()))
    text = unit(model.encode_text(tokens))
    pixels = torch.stack([preprocess(crop) for crop in crops])
    images = torch.cat([unit(model.encode_image(batch)) for batch in pixels.split(3)])
    return (images @ text.T).numpy()


def report(samples, scores):
    names = list(PROMPTS)
    fig = Figure(figsize=(18, 16), facecolor="#f5f7fa")
    axes = fig.subplots(3, 5)
    fig.suptitle("ShipRS   /   Three-prompt comparison", fontsize=22, weight="bold", y=.985)
    for i, (name, prompt) in enumerate(PROMPTS.items()):
        fig.text(.045, .945 - .019*i, f"{name}    {prompt}", fontsize=12)
    for i, (model, values) in enumerate(scores.items()):
        hits = sum(names[s.argmax()] == sample[0] for sample, s in zip(samples, values))
        print(f"{model}: {hits}/{len(samples)}")
        fig.text(.79, .945 - .019*i, f"{model}    {hits}/{len(samples)}", weight="bold", fontsize=12)
    fig.text(.045, .873, "Scores in order: Military   /   Civil   /   Cargo      •      Green = label match      •      Red = mismatch", fontsize=11)
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["crop", "source", "box_index", "label", "model", *names, "winner", "winning_prompt", "margin"])
        for i, (ax, (label, key, index, crop)) in enumerate(zip(axes.flat, samples)):
            filename = f"{label}_{Path(key).stem}_{index}.png"
            crop.save(OUT / filename)
            ax.imshow(crop)
            ax.set_axis_off()
            ax.set_title(f"{label}  /  {Path(key).stem}  #{index}", weight="bold")
            for j, (model, values) in enumerate(scores.items()):
                sims = values[i]
                winner = names[sims.argmax()]
                margin = sorted(sims)[-1] - sorted(sims)[-2]
                writer.writerow([filename, key, index, label, model, *sims, winner, PROMPTS[winner], margin])
                line = f"{model:<12} " + " ".join(f"{s:.4f}" for s in sims) + f"  {winner}"
                ax.text(.5, -.09 - .09*j, line, ha="center", transform=ax.transAxes,
                        family="monospace", fontsize=9, color="#00745a" if label == winner else "#bc4028")
    fig.subplots_adjust(top=.835, bottom=.06, left=.035, right=.965, hspace=.53, wspace=.17)
    fig.savefig(OUT / "comparison.png", dpi=130)
    print(OUT)


def score_models(crops):
    scores = {"OpenAI B/32": openai_scores(crops)}
    for arch in REMOTE_MODELS:
        gc.collect()
        print(f"Running RemoteCLIP {arch} on CPU...", flush=True)
        scores["Remote " + arch[4:].replace("-", "/")] = remote_scores(crops, arch)
    return scores


def crop_test(stem, index):
    """Compare preprocessing only. The annotation index is zero-based."""
    key = Path("ShipRSImageNet") / f"{stem}.bmp"
    image = read_image(DATA / "images" / key)
    line = (DATA / "labels" / key.with_suffix(".txt")).read_text().splitlines()[index]
    label, *coords = line.split()
    names = list(PROMPTS)
    box = from_yolo(tuple(map(float, coords)), *image.shape[1::-1])
    x, y, X, Y = map(round, box)
    tight = cv2.cvtColor(image[y:Y, x:X], cv2.COLOR_BGR2RGB)
    w, h = X-x, Y-y
    scale = 224 / max(w, h)

    def resize(width, height):
        method = cv2.INTER_AREA if max(w, h) >= 224 else cv2.INTER_CUBIC
        return Image.fromarray(cv2.resize(tight, (width, height), interpolation=method))

    fitted = resize(round(w*scale), round(h*scale))
    padded = Image.new("RGB", (224, 224), (128, 128, 128))
    padded.paste(fitted, ((224-fitted.width)//2, (224-fitted.height)//2))
    crops = [Image.fromarray(clip_crop(image, box)), resize(224, 224), padded]
    methods = ["Contextual", "Tight stretch", "Tight padded"]
    out = OUT.parent / f"crop_test_{stem}_{index}"
    out.mkdir(exist_ok=True, parents=True)
    scores = score_models(crops)
    fig = Figure(figsize=(14, 7.5), facecolor="#f5f7fa")
    fig.suptitle(f"ShipRS   /   {stem}   #{index}     ·     {names[int(label)]}     ·     {w} × {h} px box",
                 fontsize=19, weight="bold", y=.97)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(top=.85, bottom=.39, left=.04, right=.96, wspace=.17)
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "model", *names, "winner", "margin", "winning_prompt"])
        for i, (ax, method, crop) in enumerate(zip(axes, methods, crops)):
            crop.save(out / (method.lower().replace(" ", "_") + ".png"))
            ax.imshow(crop)
            ax.set_axis_off()
            ax.set_title(method, fontsize=15, weight="bold", pad=10)
            for j, name in enumerate(["Model", *names]):
                ax.text([-.04, .46, .73, 1][j], -.09, name, transform=ax.transAxes,
                        ha="left" if not j else "right", weight="bold", fontsize=11)
            for r, (model, values) in enumerate(scores.items()):
                sims = values[i]
                best = sims.argmax()
                winner = names[best]
                margin = sorted(sims)[-1] - sorted(sims)[-2]
                writer.writerow([method, model, *sims, winner, margin, PROMPTS[winner]])
                print(method, model, sims.round(5), winner)
                ypos = -.19 - .10*r
                ax.text(-.04, ypos, model, transform=ax.transAxes, fontsize=10)
                for j, value in enumerate(sims):
                    color = "#00745a" if best == int(label) else "#bc4028"
                    ax.text([.46, .73, 1][j], ypos, f"{value:.5f}", ha="right", transform=ax.transAxes,
                            fontsize=10, weight="bold" if j == best else "normal",
                            color=color if j == best else "#465369")
    fig.text(.045, .156, "Highest cosine in bold    •    Green = label match    •    Red = mismatch", weight="bold")
    for i, (name, prompt) in enumerate(PROMPTS.items()):
        fig.text(.045, .112 - i*.034, f"{name}    {prompt}", fontsize=10)
    fig.savefig(out / "comparison.png", dpi=120)
    print(out)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-test", nargs=2, metavar=("SHIPRS_STEM", "BOX_INDEX"))
    args = parser.parse_args()
    if args.crop_test:
        return crop_test(args.crop_test[0], int(args.crop_test[1]))
    OUT.mkdir(exist_ok=True, parents=True)
    samples = list(sample_boxes())
    report(samples, score_models([s[3] for s in samples]))


if __name__ == "__main__":
    main()
