"""Three views of the same box, with a frozen OpenAI CLIP image/text encoder."""
import cv2
import numpy as np
import torch

PROMPTS = ("warship", "civilian ship", "cargo ship")
SCALES = (1., 1.5, 3.)
WEIGHTS = (.50, .30, .20)


def views(image, box):
    x, y, X, Y = box
    for scale in SCALES:
        dx, dy = (X-x)*(scale-1)/2, (Y-y)*(scale-1)/2
        left, top = max(0, round(x-dx)), max(0, round(y-dy))
        patch = image[top:max(top+1, round(Y+dy)), left:max(left+1, round(X+dx))]
        method = cv2.INTER_CUBIC if max(patch.shape[:2]) < 224 else cv2.INTER_AREA
        yield cv2.resize(patch, (224, 224), interpolation=method)[:, :, ::-1]


class MultiClip:
    def __init__(self, checkpoint, cuda=False):
        from transformers import CLIPModel, CLIPTokenizer
        self.cuda = cuda and torch.cuda.is_available()
        if self.cuda:
            torch.cuda.set_per_process_memory_fraction(.18)
        model = CLIPModel.from_pretrained(checkpoint, local_files_only=True).eval()
        tokenizer = CLIPTokenizer.from_pretrained(checkpoint, local_files_only=True)
        with torch.inference_mode():
            out = model.get_text_features(**tokenizer(list(PROMPTS), padding=True, return_tensors="pt"))
            self.text = torch.nn.functional.normalize(getattr(out, "pooler_output", out).float(), dim=-1)
        self.vision = torch.nn.ModuleList([model.vision_model, model.visual_projection]).eval()
        self.gpu = None
        self.mean = torch.tensor([.48145466, .4578275, .40821073])
        self.std = torch.tensor([.26862954, .26130258, .27577711])

    @torch.inference_mode()
    def encode(self, crops):
        import copy
        x = torch.from_numpy(np.stack(crops)).float().div_(255)
        x = ((x-self.mean)/self.std).permute(0, 3, 1, 2)

        def forward(net, data):
            vec = net[1](net[0](pixel_values=data).pooler_output)
            return (torch.nn.functional.normalize(vec.float(), dim=-1).cpu() @ self.text.T).numpy()
        if self.cuda and torch.cuda.mem_get_info()[0] > 2700 * 2**20:
            try:
                if self.gpu is None:
                    self.gpu = copy.deepcopy(self.vision).half().cuda()
                return forward(self.gpu, x.half().cuda())
            except torch.cuda.OutOfMemoryError:
                self.cuda = False
        if self.gpu is not None:
            self.gpu = None
            torch.cuda.empty_cache()
        return forward(self.vision, x)


def fuse(votes, scores, civil_split=False):
    """Combine normalized DINO votes with the CLIP distribution over three short prompts."""
    cosine = np.einsum("nsc,s->nc", scores, WEIGHTS)
    logits = cosine.copy()
    if civil_split:
        logits[:,0] = -np.inf
    clip = np.exp(100 * (logits - logits.max(axis=1, keepdims=True)))
    clip /= clip.sum(axis=1, keepdims=True)
    combined = .55 * np.asarray(votes) + .45 * clip
    return combined, cosine


def decisions(index, key, boxes, vectors, scores, civil_split=False):
    if not boxes:
        return {}, {}
    votes = []
    for i in range(0, len(boxes), 128):
        votes.extend(index.vote(vectors[i:i+128], key, k=5, class_count=3, skip_military=civil_split))
    combined, cosine = fuse(votes, scores, civil_split)
    drafts, details = {}, {}
    for box, vote, prob, text in zip(boxes, votes, combined, cosine):
        order = prob.argsort()
        label = int(order[-1])
        gap = float(prob[label]-prob[order[-2]])
        small = max(box[2]-box[0],box[3]-box[1]) <= 64.000001
        disagree = np.argmax(vote) != (1 + np.argmax(text[1:]) if civil_split else np.argmax(text))
        drafts[box] = (label, bool(disagree or gap < .15), small)
        details[box] = (text.tolist(), prob.tolist(), vote)
    return drafts, details


def load_scores(root):
    result = {}
    for file in sorted((root/'clip').glob('*.npz')):
        with np.load(file, allow_pickle=False) as batch:
            for key, box, scores in zip(batch['keys'],batch['boxes'],batch['scores']):
                result.setdefault(str(key), {})[tuple(box)] = scores
    return result
