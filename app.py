import base64
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import streamlit as st
from inference import NAMES, build_label, load_models, model_hashes, reconstruct, tile_seed, to_rgb

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Fieldscope | Photo studio", page_icon="🌿", layout="wide")
st.markdown("""<style>
.block-container{max-width:1140px;padding-top:3rem}
h1,h2,h3{font-family:system-ui!important;letter-spacing:-.04em}
.stApp{background:#f6f8f5}
[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:16px}
button[kind="primary"]{background:#246442;border-color:#246442}
</style>""",unsafe_allow_html=True)
DESCRIPTIONS={"SRGAN":"Adversarial model: crisp texture, may add detail that was not there","SR3":"Diffusion model: builds the image step by step, can look noisy","SwinIR":"Transformer model: usually the closest match to the original"}
def restore_model_files():
    # Restore missing deployment assets from the group's existing package.
    archive = ROOT/"Fieldscope_Streamlit.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            for item in z.namelist():
                if item.startswith("models/") and len(Path(item).parts)==2 and ".." not in Path(item).parts and not item.endswith("/"):
                    dest=ROOT/item
                    if not dest.exists():
                        dest.parent.mkdir(exist_ok=True)
                        dest.write_bytes(z.read(item))

@st.cache_resource
def models():
    restore_model_files()
    return load_models()

def active_model_hashes():
    """sha256 of the weight files load_models() reads (cached per app run)."""
    restore_model_files()
    return model_hashes()

COLORS = {"current": "#1e7a3c", "outdated": "#b45309", "unknown": "#b45309"}

def version_html(name, digest):
    text, detail, state = build_label(name, digest)
    return (f'<span style="color:{COLORS[state]};font-weight:600">{text}</span>'
            f' <span style="color:#6b7280">· build {digest[:8]}</span>')

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)

def _highpass(gray):
    k = 5
    p = np.pad(gray, k // 2, mode="edge")
    ii = np.pad(p, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    mean = (ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]) / (k * k)
    return gray - mean

def _window_mean(a, k):
    ii = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]) / (k * k)

def detail_crop(outputs, side):
    """Top-left of the side x side window (output pixels) where the model outputs differ most in fine detail."""
    grays = [np.asarray(o.convert("RGB"), dtype=np.float32) @ LUMA / 255 for o in outputs]
    hp = np.stack([_highpass(g) for g in grays])
    disagreement = hp.var(axis=0)
    detail = (hp ** 2).mean(axis=0)
    score = _window_mean(disagreement + 0.25 * detail, side)
    step = max(1, side // 8)
    ys = sorted(set(range(0, score.shape[0], step)) | {score.shape[0] - 1})
    xs = sorted(set(range(0, score.shape[1], step)) | {score.shape[1] - 1})
    _, x, y = max((score[y, x], x, y) for y in ys for x in xs)
    return int(x), int(y)

def pixel_image(column, photo, caption):
    buf = io.BytesIO()
    photo.save(buf, "PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    column.markdown(
        f'<img src="data:image/png;base64,{data}" style="width:100%;image-rendering:pixelated;image-rendering:crisp-edges;border-radius:6px">'
        f'<div style="font-size:.85rem;margin:.25rem 0 .5rem">{caption}</div>',
        unsafe_allow_html=True)

st.caption("FIELDSCOPE  /  AGRICULTURAL IMAGING")
st.title("Photo enlargement studio")
st.write("Upload a plant photo to compare three estimates of how it would look at a higher resolution.")
st.caption("How it works: upload a photo, press Generate, then compare the SRGAN, SR3 and SwinIR results with a standard resize. PNG, JPG and WebP are supported; small or low-resolution photos work best.")
model_status = st.container()
def show_model_status():
    """Status line near the top; called last so it reflects models loaded during this run."""
    try:
        hashes = active_model_hashes()
        states = [build_label(n, hashes[n])[2] for n in NAMES]
        parts = " &nbsp;·&nbsp; ".join(f"<b>{n}</b> {version_html(n, hashes[n])}" for n in NAMES)
        with model_status:
            st.markdown(f'<div style="font-size:.9rem;padding:.4rem .75rem;border:1px solid #d9e2d6;border-radius:8px;background:white;margin-bottom:.5rem">'
                        f'Model versions: {parts}</div>', unsafe_allow_html=True)
            if any(state != "current" for state in states):
                st.warning("One or more models are not the latest fine-tuned build (v2). If this is the deployed app, reboot it or check that the latest package is deployed.")
    except (OSError, ValueError, KeyError):
        model_status.caption("Model versions: could not read the model files.")



studio, scores = st.tabs(["Photo studio", "Model results"])
with scores:
    st.subheader("Results on 79 held-out crop pairs")
    st.table([dict(Model=n,PSNR=p,SSIM=s,LPIPS=l) for n,p,s,l in [
        ("SRGAN",22.1228,.6276,.2527),("SR3",20.0928,.4252,.4280),
        ("SwinIR",23.1242,.6950,.2857),("Bicubic",21.4282,.5703,.5206)]])
    st.caption("Higher PSNR and SSIM indicate closer pixel and structure matches. Lower LPIPS indicates a closer perceptual match.")
def enlarge(im, bar):
    w,h=im.size
    if im.size==(64,64):
        with st.spinner("Running SRGAN, SR3 and SwinIR…"):
            return reconstruct(im,models())
    pad=np.pad(np.asarray(im),((8,64),(8,64),(0,0)),mode="edge")
    padded=Image.fromarray(pad)
    canvases={n:Image.new("RGB",(4*w,4*h)) for n in NAMES}
    total=((w+47)//48)*((h+47)//48)
    count=0
    for y in range(0,h,48):
        for x in range(0,w,48):
            tiles=reconstruct(padded.crop((x,y,x+64,y+64)),models(),tile_seed(x//48,y//48))
            for n,raw in tiles.items():
                with Image.open(io.BytesIO(raw)) as tile:
                    center=tile.crop((32,32,32+4*min(48,w-x),32+4*min(48,h-y)))
                    canvases[n].paste(center,(4*x,4*y))
            count+=1
            bar.progress(count/total,text=f"Running SRGAN, SR3 and SwinIR · region {count} of {total}")
    results={}
    for n,canvas in canvases.items():
        buf=io.BytesIO()
        canvas.save(buf,"PNG")
        results[n]=buf.getvalue()
    return results

with studio:
    upload=st.file_uploader("Choose a photo",type=["png","jpeg","jpg","webp"],help="PNG, JPG or WebP. Leave empty to try the project sample.")
    raw=upload.getvalue() if upload else (ROOT/"sample.png").read_bytes()
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.width*opened.height>32000000:
                st.warning("Please export a copy under 32 megapixels for this hosted demo.")
                show_model_status()
                st.stop()
            im=to_rgb(ImageOps.exif_transpose(opened))
    except (OSError,UnidentifiedImageError,Image.DecompressionBombError):
        st.error("This image could not be decoded. Try a JPEG or PNG copy.")
        show_model_status()
        st.stop()
    if upload and min(im.size) >= 256 and st.checkbox("Test against the original photo (synthetic clean-downscale test)"):
        st.info("Synthetic test: the input is a clean bicubic 64 × 64 shrink of a sharp region, the same way the training images were made. It does not reflect real blurry, noisy or compressed photos, so results here look better than on real uploads.")
        st.caption("Choose a 256 × 256 region of a sharp photo. Only a 64 × 64 bicubic reduction goes into the models.")
        def position(label, length):
            return st.slider(label, 0, length - 256, (length - 256)//2) if length > 256 else 0
        x = position("Reference crop X", im.width)
        y = position("Reference crop Y", im.height)
        reference = im.crop((x,y,x+256,y+256))
        small = reference.resize((64,64), Image.Resampling.BICUBIC)
        a,b = st.columns(2)
        a.image(reference, caption="Original reference", width=256)
        b.image(small.resize(reference.size, Image.Resampling.NEAREST), caption="Actual input · pixels magnified", width=256)
        token = (hashlib.sha256(raw).digest(), x, y)
        if st.button("Reconstruct this region", type="primary"):
            with st.spinner("Running the three models"):
                st.session_state.trial = (token, reconstruct(small, models()))
        trial = st.session_state.get("trial")
        if trial and trial[0] == token:
            name = st.selectbox("Compare model", NAMES, index=list(NAMES).index("SwinIR"))
            with Image.open(io.BytesIO(trial[1][name])) as output:
                baseline = small.resize(reference.size, Image.Resampling.BICUBIC)
                for col, title, photo in zip(st.columns(3), ["Bicubic", name, "Original reference"], [baseline, output, reference]):
                    col.image(photo, caption=title, width=256)
                def error(photo):
                    return np.abs(np.asarray(photo,dtype=float)-np.asarray(reference,dtype=float)).mean(axis=2)
                ea, eb = error(baseline), error(output)
                st.caption("Mean absolute RGB error in pixel levels (0–255). Lower is closer to this reference.")
                st.write(f"Bicubic {ea.mean():.2f} · {name} {eb.mean():.2f}")
                if st.checkbox("Locate errors"):
                    for col, title, err in zip(st.columns(2), ["Bicubic error", name+" error"], [ea, eb]):
                        col.image(np.clip(err*4,0,255).astype("uint8"), caption=title+" · brighter means larger error (4× display gain)", width=256)
        show_model_status()
        st.stop()
    if not upload:
        st.info("You are looking at the project sample. Upload your own photo above to try it.")
    with st.container(border=True):
        left,right=st.columns([1,2])
        left.image(im,width=240)
        right.subheader(upload.name if upload else "Sample plant photo")
        right.write(f"Original · {im.width} × {im.height} pixels")
        work=im.copy()
        box=(0,0,im.width,im.height)
        if max(im.size)>512:
            side=256
            right.info(f"This photo is already high-res. Choose a {min(side,im.width)} × {min(side,im.height)} pixel region to enlarge; the full photo is not shrunk.")
            def region(label, length):
                return right.slider(label, 0, length-side, (length-side)//2, key=label) if length > side else 0
            rx=region("Region X", im.width)
            ry=region("Region Y", im.height)
            box=(rx,ry,rx+min(side,im.width),ry+min(side,im.height))
            work=im.crop(box)
        right.caption(f"Working input {work.width} × {work.height}  →  output {work.width*4} × {work.height*4}")
        run=right.button("Generate 4× comparison",type="primary")
    key=(hashlib.sha256(raw).digest(),box)
    if run:
        bar=st.progress(0,text="Loading the three models…")
        try:
            st.session_state.result=(key,enlarge(work,bar))
        except (RuntimeError,OSError,ValueError,KeyError) as exc:
            st.error("Something went wrong while enlarging this photo. Try a smaller region or a different copy of the photo.")
            with st.expander("Technical details"):
                st.code(str(exc))
        finally:
            bar.empty()
    result=st.session_state.get("result")
    if result and result[0]==key:
        outputs = {}
        for n in NAMES:
            with Image.open(io.BytesIO(result[1][n])) as opened:
                outputs[n] = opened.convert("RGB")
        baseline = work.resize((4*work.width, 4*work.height), Image.Resampling.BICUBIC)
        out_w, out_h = baseline.size
        side = min(64, out_w, out_h)
        auto_x, auto_y = detail_crop([outputs[n] for n in NAMES], side)
        st.subheader("Close-up comparison")
        st.caption("The same small area from each output, magnified with nearest-neighbor so every pixel stays sharp. "
                   "It starts on the area where the three models differ most in fine detail; use the sliders to move it. "
                   "Bicubic is the standard resize baseline.")
        token = hashlib.sha256(key[0] + repr(key[1]).encode()).hexdigest()[:12]
        def offset(column, label, length, default):
            return column.slider(label, 0, length - side, default, key=f"{label}-{token}") if length > side else 0
        cx, cy = st.columns(2)
        x = offset(cx, "Close-up horizontal position", out_w, auto_x)
        y = offset(cy, "Close-up vertical position", out_h, auto_y)
        crop_box = (x, y, x + side, y + side)
        zoom = max(1, 320 // side)
        shown_hashes = active_model_hashes()
        columns = st.columns(4)
        for column, title in zip(columns, ["Bicubic", *NAMES]):
            photo = baseline if title == "Bicubic" else outputs[title]
            close = photo.crop(crop_box).resize((side * zoom, side * zoom), Image.Resampling.NEAREST)
            caption = f"<b>{title}</b>"
            if title != "Bicubic":
                caption += f"<br>{version_html(title, shown_hashes[title])}"
            pixel_image(column, close, caption)
        st.caption(f"Close-up area: {side} × {side} output pixels at ({x}, {y}), shown at {zoom}× · outlined in yellow on the full images below.")
        st.subheader("Full images")
        for col,n in zip(st.columns(3),NAMES):
            with col.container(border=True):
                st.subheader(n)
                st.markdown(version_html(n, shown_hashes[n]), unsafe_allow_html=True)
                st.caption(f"{DESCRIPTIONS[n]} · {work.width*4} × {work.height*4} pixels")
                marked = outputs[n].copy()
                ImageDraw.Draw(marked).rectangle((x, y, x + side - 1, y + side - 1), outline=(255, 214, 0), width=max(2, out_w // 128))
                st.image(marked, width=320)
                st.download_button("Download PNG",result[1][n],file_name=n+"-4x.png",mime="image/png",key=n)
    st.caption("The models estimate missing texture from agricultural training examples. Very small or blurred features may look plausible while differing from the original.")

show_model_status()
