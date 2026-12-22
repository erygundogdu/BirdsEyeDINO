"""Full-frame Ultralytics VLM1 demo. Run with python vlm_demo.py."""
import io
import json
import os
import queue
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import requests
from PIL import Image, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parents[1] / 'Ship_2Class_Training/images'
SAMPLES = ['ShipRSImageNet/100001678.bmp', 'ShipRSImageNet/000207.bmp',
           'YOLODIOR-R/train/13357.jpg', 'YOLODIOR-R/test/14948.jpg']
GROUPS = {
    'Military': ['warship', 'naval patrol vessel', 'aircraft carrier'],
    'Civil': ['fishing boat', 'tugboat', 'passenger ferry', 'yacht', 'speedboat'],
    'Cargo': ['container ship', 'bulk carrier', 'oil tanker', 'general cargo ship']
}
COLORS = {'Military': '#ff7777', 'Civil': '#5fe4ef', 'Cargo': '#ffda59'}
LABELS = {prompt: label for label, prompts in GROUPS.items() for prompt in prompts}
URL = 'https://api.ultralytics.com/v1/predict'


def encode(im):
    for fmt, opts in [('PNG', {})] + [('JPEG', {'quality': q}) for q in (97, 90, 80, 65)]:
        buf = io.BytesIO()
        im.save(buf, fmt, **opts)
        if buf.tell() < 4_400_000:
            return fmt, buf.getvalue()
    raise ValueError('Görüntü API boyut sınırını aşıyor. Kırpma veya küçültme yapılmadı.')


def predict(key, fmt, payload):
    ext = 'png' if fmt == 'PNG' else 'jpeg'
    response = requests.post(URL, headers={'Authorization': 'Bearer ' + key},
        data={'model': 'vlm-4b', 'task': 'detect', 'classes': list(LABELS)},
        files={'file': ('scene.' + ext, payload, 'image/' + ext)},
        timeout=(10, 150), allow_redirects=False)
    if response.status_code != 200:
        reason = {401: 'API anahtarını kontrol edin.', 402: 'Hesap bakiyesi yetersiz.',
                  403: 'Erişim reddedildi.', 413: 'Dosya çok büyük.',
                  429: 'İstek sınırına ulaşıldı.', 503: 'Servis şu anda yanıt vermiyor.'}
        raise RuntimeError(f'HTTP {response.status_code}   ' + reason.get(response.status_code, 'İstek başarısız.'))
    results = response.json()['images'][0]['results']
    boxes = []
    for obj in results:
        prompt = obj['name'].strip().lower()
        coords = [float(obj['box'][k]) for k in ('x1', 'y1', 'x2', 'y2')]
        boxes.append(dict(label=LABELS[prompt], prompt=prompt, xyxy=coords))
    return boxes


class Demo:
    def __init__(self, win):
        self.win = win
        win.title('BirdsEyeDINO   /   Ultralytics VLM1 4B')
        win.geometry('1150x800')
        win.minsize(840, 560)
        self.q = queue.Queue()
        self.image = self.boxes = None
        self.zoom = 1
        self.busy = False
        side = ttk.Frame(win, padding=18, width=305)
        side.pack(side='left', fill='y')
        side.pack_propagate(False)

        def caption(s, **kwargs):
            lab = ttk.Label(side, text=s, wraplength=268, **kwargs)
            lab.pack(fill='x', pady=4)
            return lab

        caption('VLM1  /  4B', font=('Segoe UI', 18, 'bold'))
        caption('Tam görüntü  ·  Kırpma yok')
        self.samples = ttk.Combobox(side, state='readonly', values=[s for s in SAMPLES if (ROOT/s).exists()])
        self.samples.pack(fill='x', pady=4)
        self.samples.bind('<<ComboboxSelected>>', lambda e: self.load(ROOT/self.samples.get()))
        self.choose = ttk.Button(side, text='Başka görüntü aç…', command=self.browse)
        self.choose.pack(fill='x')
        self.info = caption('')
        for name, words in GROUPS.items():
            caption(name + '  /  ' + ', '.join(words), foreground={'Civil':'#00647a','Military':'#b42a35','Cargo':'#896000'}[name])
        caption('Ultralytics API anahtarı')
        self.key = ttk.Entry(side, show='•')
        self.key.pack(fill='x')
        self.key.insert(0, os.getenv('ULTRALYTICS_API_KEY', ''))
        ttk.Button(side, text='Platform → Settings → API Keys ↗', command=lambda: webbrowser.open('https://platform.ultralytics.com/')).pack(fill='x', pady=4)
        caption('Yalnızca seçili kare ve sınıf adları Ultralytics’e gider. Anahtar diske kaydedilmez.')
        self.submit = ttk.Button(side, text='Ultralytics’e gönder ve tespit et', command=self.run)
        self.submit.pack(fill='x', pady=6)
        self.save = ttk.Button(side, text='Kutuları JSON olarak kaydet…', command=self.export, state='disabled')
        self.save.pack(fill='x')
        self.status = ttk.Label(win, text='Henüz tahmin yok.', padding=10, wraplength=500)
        self.status.pack(side='bottom', fill='x')
        ttk.Label(win, text='Tekerlek ile yakınlaştır   ·   Sürükleyerek gez   ·   Çift tıkla ve sığdır', padding=8).pack(side='bottom')
        c = self.canvas = tk.Canvas(win, bg='#101d29', highlightthickness=0)
        c.pack(fill='both', expand=True)
        c.bind('<Configure>', self.draw)
        c.bind('<MouseWheel>', self.wheel)
        c.bind('<ButtonPress-1>', lambda e: c.scan_mark(e.x, e.y))
        c.bind('<B1-Motion>', lambda e: c.scan_dragto(e.x, e.y, gain=1))
        c.bind('<Double-Button-1>', self.reset)
        if self.samples['values']:
            self.samples.current(0)
            self.load(ROOT/self.samples.get())

    def browse(self):
        f = filedialog.askopenfilename(filetypes=[('Görüntü', '*.bmp *.jpg *.jpeg *.png *.tif *.tiff')])
        if f:
            self.samples.set('')
            self.load(Path(f))

    def load(self, path):
        try:
            with Image.open(path) as src:
                im = ImageOps.exif_transpose(src).convert('RGB')
            im.info.clear()
            self.fmt, self.payload = encode(im)
        except Exception as exc:
            self.samples.set('')
            messagebox.showerror('Görüntü açılamadı', str(exc))
            return
        self.path, self.image, self.boxes = path, im, None
        self.info.config(text=f'{path.name}   {im.width} × {im.height} px\n{self.fmt}   {len(self.payload)/1e6:.2f} MB')
        self.save.config(state='disabled')
        self.status.config(text='Önizleme hazır. Henüz gönderilmedi.')
        self.reset()

    def reset(self, event=None):
        self.zoom = 1
        self.draw()

    def wheel(self, event):
        self.zoom = min(5, max(1, self.zoom * (1.25 if event.delta > 0 else .8)))
        self.draw()

    def draw(self, event=None):
        if self.image is None:
            return
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        scale = min(w/self.image.width, h/self.image.height) * self.zoom
        size = tuple(max(1, round(n*scale)) for n in self.image.size)
        self.photo = ImageTk.PhotoImage(self.image.resize(size, Image.Resampling.BILINEAR))
        c.delete('all')
        c.config(scrollregion=(0, 0, max(size[0], w), max(size[1], h)))
        x, y = max(0, (w-size[0])/2), max(0, (h-size[1])/2)
        c.create_image(x, y, image=self.photo, anchor='nw')
        for obj in self.boxes or []:
            a,b,d,e = [v*scale for v in obj['xyxy']]
            color = COLORS[obj['label']]
            c.create_rectangle(x+a,y+b,x+d,y+e,outline=color,width=2)
            t = c.create_text(x+a, max(y,y+b-18), text=obj['label'], anchor='nw', font=('Segoe UI',10,'bold'))
            c.create_rectangle(*c.bbox(t), fill=color, outline='')
            c.tag_raise(t)

    def run(self):
        if self.busy or self.image is None:
            return
        key = self.key.get().strip()
        if not key:
            self.status.config(text='Platform → Settings → API Keys bölümünden anahtar oluşturup soldaki alana yapıştırın.')
            self.key.focus_set()
            return
        self.busy = True
        for widget in (self.choose, self.samples, self.submit, self.save):
            widget.config(state='disabled')
        self.status.config(text='Tam görüntü işleniyor…')
        def worker():
            try:
                self.q.put(predict(key, self.fmt, self.payload))
            except RuntimeError as exc:
                self.q.put(str(exc))
            except requests.RequestException:
                self.q.put('Ağ veya zaman aşımı hatası. Bağlantınızı kontrol edin.')
            except Exception:
                self.q.put('API yanıtı beklenen kutu biçiminde değil.')
        threading.Thread(target=worker, daemon=True).start()
        self.win.after(100, self.poll)

    def poll(self):
        try:
            result = self.q.get_nowait()
        except queue.Empty:
            self.win.after(100, self.poll)
            return
        self.busy = False
        self.samples.config(state='readonly')
        self.choose.config(state='normal')
        self.submit.config(state='normal')
        if isinstance(result, str):
            self.status.config(text=result)
            self.boxes = None
        else:
            self.boxes = result
            counts = [f"{label} {sum(o['label']==label for o in result)}" for label in GROUPS]
            self.status.config(text=f'{len(result)} tespit   /   ' + '   ·   '.join(counts))
            self.save.config(state='normal')
        self.draw()

    def export(self):
        f = filedialog.asksaveasfilename(defaultextension='.json', initialfile=self.path.stem+'.vlm.json')
        if f:
            data = dict(image=self.path.name, size=self.image.size, model='vlm-4b',
                        classes=GROUPS, detections=self.boxes)
            Path(f).write_text(json.dumps(data, indent=2), encoding='utf8')


if __name__ == '__main__':
    window = tk.Tk()
    Demo(window)
    window.mainloop()

