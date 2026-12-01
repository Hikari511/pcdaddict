"""Generate evidence from active local artifacts. Run from any directory."""
from pathlib import Path
from importlib.metadata import version
from functools import lru_cache
import hashlib
import json
import platform
import sys
import textwrap
import zipfile
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.spatial.distance import cosine
from skimage.feature import hog, local_binary_pattern

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from image_features import extract_features

RAW = ROOT / "data/raw/extracted"
PRO = ROOT / "data/processed"
RES = ROOT / "results"
PAPER = RES / "figures/paper"
ZIP = ROOT / "PCD_Batik_Nitik_Paper_Evidence_v01.zip"
CREDIT = "Batik Nitik 960 · Minarno, Nugroho & Soesanti · Mendeley Data · doi:10.17632/sgh484jxzy.3"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"svg.fonttype":"none"})
def table(folder, name):
    return pd.read_csv(folder / (name + "_v01.csv"), float_precision="round_trip")

def export(fig, out, name, svg=False):
    for ext in (["png","pdf","svg"] if svg else ["png","pdf"]):
        fig.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    with Image.open(out / (name+".png")) as im:
        assert abs(im.info["dpi"][0]-300)<0.1
        im.verify()

def dataset(m,out):
    active=m[m.include_pilot].sort_values(["class_id","source_id"])
    classes=sorted(active.class_id.unique())
    chosen=[classes[i] for i in np.linspace(0,len(classes)-1,8).round().astype(int)]
    a=active[active.class_id.isin(chosen)].groupby("class_id").head(1)
    b=active[active.class_id==chosen[0]]
    samples=pd.concat([a.assign(panel="a"),b.assign(panel="b")])
    assert len(a)==8 and len(b)==b.sha256.nunique()==4
    fig,axes=plt.subplots(3,4,figsize=(7.5,7.5))
    fig.subplots_adjust(top=.91,bottom=.10,hspace=.58,wspace=.10)
    for ax,row in zip(axes.flat,samples.itertuples()):
        with Image.open(RAW/row.relative_path) as im:
            ax.imshow(im.convert("RGB"))
        ax.axis("off")
        ax.set_title(f"{row.motif_name}\nID {row.class_id}.{row.source_id}",fontsize=9)
    fig.text(.125,.975,"(a)  Motif diversity across eight classes",weight="bold")
    fig.text(.125,.367,"(b)  Four sources from one motif",weight="bold")
    fig.text(.5,.055,"Original source photographs. IDs denote class and source number.",ha="center")
    fig.text(.5,.026,CREDIT,ha="center",fontsize=8)
    export(fig,out,"fig01_dataset")
    samples.to_csv(out/"fig01_samples.csv",index=False)
    return samples

def framework(out,stats):
    (out/"fig02_protocol.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    fig,ax=plt.subplots(figsize=(7.5,7.4)); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    def box(x,y,label):
        ax.text(x,y,label,ha="center",va="center",fontsize=10,
                bbox=dict(boxstyle="round,pad=.42",fc="#f4f6f7",ec="#45565c"))
    def edge(x,y,X,Y):
        ax.annotate("",xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",color="#48555b"))
    ax.text(.03,.973,"(a)  Dataset audit and retrieval protocol",weight="bold")
    for y,label in [(.90,"Batik Nitik 960  ·  960 images  ·  60 motif classes"),
                    (.79,"Separate 240 sources from 720 rotations\nSHA-256 audit: exclude class 48 (four identical source hashes)"),
                    (.67,"236 sources  ·  59 classes  ·  4 rounds\nGrayscale and resize to 128 × 128")]:
        box(.5,y,label)
    edge(.5,.874,.5,.833);edge(.5,.751,.5,.709)
    for x,label in [(.25,"59 queries per round\nGaussian blur: σ = 0, 1, 2, 3"),(.75,"177 gallery sources per round\nClean throughout: σ = 0")]:
        edge(.5,.631,x,.581);box(x,.54,label);edge(x,.501,.5,.444)
    box(.5,.417,"Query and gallery images enter each branch below")
    ax.text(.02,.355,"(b)  Independent\n       comparisons",weight="bold",fontsize=9)
    for x,label in [(.17,"HOG"),(.50,"Global LBP"),(.83,"Spatial LBP 4 × 4")]:
        edge(.5,.388,x,.30);box(x,.25,label+"\nquery vs. gallery\ncosine distance")
        edge(x,.196,x,.153)
        ax.text(x,.13,"Rank 177 candidates",ha="center",fontsize=9)
    ax.text(.5,.04,"Evaluate each ranking: P@1, mAP@5, FTR and failure analysis.",ha="center",weight="bold")
    export(fig,out,"fig02_framework",True)

@lru_cache(maxsize=128)
def pixels(path,sigma):
    # Pixel path from 08d; the main evaluator exposes only vectors.
    g=cv2.imread(str(RAW/path),cv2.IMREAD_GRAYSCALE)
    g=cv2.resize(g,(128,128),interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g,(0,0),sigmaX=sigma,sigmaY=sigma) if sigma else g

@lru_cache(maxsize=256)
def vector(path,sigma,method):
    expected=extract_features(RAW/path,sigma)[method]
    g=pixels(path,sigma)
    if method=="hog":
        actual=hog(g,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm="L2-Hys")
    else:
        actual=np.histogram(local_binary_pattern(g,8,1,"uniform"),bins=np.arange(11))[0]
        actual=actual/actual.sum()
    np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
    return expected

RULES=["HOG: correct Top-1 at every sigma; at least one relevant image changes rank from 0 to 3.",
       "HOG: correct Top-1 at sigma 0 and incorrect at sigma 3.",
       "Global LBP: non-Sari Mulat query; Top-1 is Sari Mulat at each of sigma 1, 2 and 3."]
def select(r,meta):
    pools=[[],[],[]]
    for (method,fold,path),g in r.groupby(["method","round","query_path"]):
        best=g[g["rank"]==1].set_index("sigma").sort_index()
        if method=="hog":
            rel=g[g.relevant].pivot(index="gallery_path",columns="sigma",values="rank")
            if best.relevant.all() and (rel[0]!=rel[3]).any(): pools[0].append((fold,path))
            if best.loc[0,"relevant"] and not best.loc[3,"relevant"]: pools[1].append((fold,path))
        elif meta.loc[path,"motif_name"]!="Sari Mulat" and best.loc[[1,2,3],"gallery_path"].map(meta.motif_name).eq("Sari Mulat").all():
            pools[2].append((fold,path))
    return [(len(pool),*min(pool)) for pool in pools]

def retrieval(r,q,s,meta,out):
    rows=[]; cases=[]
    titles=["Relevant images change rank","Correct to incorrect Top-1","Top-1 concentrates on Sari Mulat"]
    for i,(count,fold,path) in enumerate(select(r,meta)):
        method=["hog","hog","lbp"][i]; letter="abc"[i]
        g=r[(r.method==method)&(r["round"]==fold)&(r.query_path==path)]
        case=dict(panel=letter,method=method,round=int(fold),query_path=path,eligible=count,rule=RULES[i])
        cases.append(case)
        fig,axes=plt.subplots(4,6,figsize=(8.4,8.5))
        fig.subplots_adjust(left=.02,right=.98,top=.885,bottom=.105,wspace=.13,hspace=.48)
        fig.text(.02,.967,f"({letter})  {titles[i]}",fontsize=14,weight="bold")
        fig.text(.02,.925,f"{['HOG','HOG','Global LBP'][i]}  /  round {fold}  /  query: {Path(path).stem}",fontsize=11)
        fold_s=s[s["round"]==fold].set_index("relative_path")
        assert fold_s.loc[path,"role"]=="query"
        for sigma,axs in enumerate(axes):
            full=g[g.sigma==sigma].sort_values("rank"); top=full.head(5)
            assert full.gallery_path.is_unique and set(full.gallery_path)==set(fold_s[fold_s.role=="gallery"].index)
            assert list(full["rank"])==list(range(1,178)) and full.distance.is_monotonic_increasing
            actual=q[(q.query_path==path)&(q["round"]==fold)&(q.sigma==sigma)&(q.method==method)].iloc[0]
            assert actual.top1_path==top.iloc[0].gallery_path and actual.p_at_1==int(top.iloc[0].relevant)
            axs[0].imshow(pixels(path,sigma),cmap="gray",vmin=0,vmax=255); axs[0].set_title(f"Query   σ = {sigma}",weight="bold")
            for ax,t in zip(axs[1:],top.itertuples()):
                m=meta.loc[t.gallery_path]; rel=bool(t.relevant)
                assert rel==(m.class_id==meta.loc[path,"class_id"])
                dist=cosine(vector(path,sigma,method),vector(t.gallery_path,0,method))
                assert abs(dist-t.distance)<1e-10
                ax.imshow(pixels(t.gallery_path,0),cmap="gray",vmin=0,vmax=255)
                ax.set_title(f"#{t.rank}   "+("REL" if rel else "NON"),weight="bold" if rel else "normal")
                ax.set_xlabel(textwrap.fill(m.motif_name,16)+f" · {m.source_id}\nd = {t.distance:.5f}",fontsize=8)
                rows.append(dict(panel=letter,method=method,round=fold,sigma=sigma,query_path=path,gallery_path=t.gallery_path,
                                 gallery_motif=m.motif_name,gallery_source=m.source_id,rank=t.rank,relevant=rel,distance=t.distance,recomputed=dist))
            for ax in axs:
                ax.set_xticks([]);ax.set_yticks([])
        fig.text(.02,.042,"Rows show increasing query blur. Gallery images stay clean. REL = same motif; NON = different motif.",fontsize=9)
        fig.text(.02,.020,"Distance is cosine distance. Gallery labels give motif and source number.",fontsize=9)
        export(fig,out,"fig06"+letter+"_top5")
    data=pd.DataFrame(rows); assert len(data)==60
    data.to_csv(out/"fig06_rank_evidence.csv",index=False)
    (out/"fig06_selection.json").write_text(json.dumps(cases,indent=2),encoding="utf8")
    return cases,data

def run():
    m=table(PRO,"manifest_sources"); s=table(PRO,"query_gallery_splits")
    r=table(RES,"blur_ranking"); q=table(RES,"blur_query")
    assert not r.duplicated(["method","sigma","round","query_path","gallery_path"]).any()
    assert set(r.method)=={"lbp","hog"} and set(r.sigma)=={0,1,2,3}
    jpg=list(RAW.rglob("*.jpg"))
    assert len(jpg)==960 and sum("_rotate_" in x.stem for x in jpg)==720
    assert len(m)==240 and m.class_id.nunique()==60 and m.sha256.nunique()==237
    assert set(m[~m.include_pilot].class_id)=={48} and m[m.class_id==48].sha256.nunique()==1
    for row in m.itertuples():
        assert hashlib.sha256((RAW/row.relative_path).read_bytes()).hexdigest()==row.sha256
    assert m[m.include_pilot].sha256.nunique()==236 and set(s.relative_path)==set(m[m.include_pilot].relative_path)
    sizes=s.groupby(["round","role"]).size().unstack()
    assert sizes.shape==(4,2) and sizes["query"].eq(59).all() and sizes.gallery.eq(177).all()
    stats=dict(images=960,classes=60,sources=240,rotations=720,source_hashes=237,excluded_class=48,
               evaluation_sources=236,evaluation_classes=59,rounds=4,query_per_round=59,gallery_per_round=177,
               size=[128,128],query_sigma=[0,1,2,3],gallery_sigma=0,independent_descriptors=["hog","lbp","lbp_spatial"])
    PAPER.mkdir(parents=True,exist_ok=True)
    samples=dataset(m,PAPER);framework(PAPER,stats)
    cases,d=retrieval(r,q,s,m.set_index("relative_path"),PAPER)
    packages=["numpy","pandas","scipy","scikit-image","matplotlib","Pillow"]
    env="Python "+platform.python_version()+" / "+platform.system()+" "+platform.machine()+"; OpenCV "+cv2.__version__+"; "+", ".join(n+" "+version(n) for n in packages)
    (ROOT/"requirements-09D2.txt").write_text("\n".join(n+"=="+version(n) for n in packages)+"\nopencv-python=="+cv2.__version__+"\n",encoding="utf8")
    # OpenCV's wheel build suffix can vary by distribution; allow matching upstream releases.
    req=ROOT/"requirements-09D2.txt"
    req.write_text(req.read_text().replace("opencv-python=="+cv2.__version__,"opencv-python=="+cv2.__version__+".*"),encoding="utf8")
    (ROOT/"README-09D2.md").write_text("""# CBIR Batik Nitik - evidence v01

Start with docs/09D2_figure_generation_report.md and results/figures/paper/. CSV paths are relative to the project. For inspection alone no raw data or Python is needed.
To regenerate in a fresh copy, restore the Batik Nitik 960 archive contents under data/raw/extracted/ so that manifest relative paths resolve. Install the libraries in requirements-09D2.txt in a compatible Python environment, then run python src/paper/09d2_generate.py from a fresh unpacked package without the ZIP. This rebuilds only 09D.2 artifacts. Earlier evaluators write their own legacy CSV outputs.
Source photographs: Minarno, Nugroho and Soesanti, Batik Nitik 960, Mendeley Data, https://doi.org/10.17632/sgh484jxzy.3 . Image provider: PPBI Sekar Jagad Yogyakarta, Winotosasto Batik collection, APIPS Gallery. Panels use local source JPGs. Archive version of the local raw copy was not independently authenticated.
""",encoding="utf8")
    report=ROOT/"docs/09D2_figure_generation_report.md"
    msg=["# 09D.2 - Validasi scientific figures","## Data dan pemilihan",
         "Figure 01 memakai JPG asli dari manifest_sources_v01. Dari kelas aktif terurut, pilih delapan indeks merata (linspace, pembulatan terdekat), gunakan source_id terkecil. Panel b mencakup empat sumber kelas terpilih pertama. Sampel sistematis ini ilustratif. Nama dan ID: "+", ".join(Path(p).stem for p in samples.relative_path)+". Seluruh 240 SHA-256 cocok; panel b memiliki empat hash berbeda.",
         "Figure 02 mengikuti manifest, query_gallery_splits_v01, evaluator 04c/05b/07b serta modul fitur. Hitungan dan parameter diagram ada di fig02_protocol.json. Terverifikasi 960 JPG, 720 rotasi, 240 sumber, 237 hash unik; empat sumber kelas 48 berhash sama. Empat putaran masing-masing memuat 59 query dan 177 gallery. Setiap descriptor dibandingkan hanya dengan descriptor sejenis.",
         "Figure 06 memakai blur_ranking_v01 dan blur_query_v01 aktif serta split dan manifest. Pilih kandidat pertama menurut (round, query_path) secara leksikografis. Daftar berikut menyajikan gallery berurutan dari rank 1 sampai 5; CSV pendamping menyimpan presisi penuh.",
         "## Kasus retrieval"]
    for c in cases:
        msg.append(f"### Panel {c['panel']} - {Path(c['query_path']).stem}, putaran {c['round']}\n\n{c['rule']} Kandidat: {c['eligible']}.")
        msg.append("\n".join(f"- Sigma {n}: "+", ".join(Path(x).stem for x in g.gallery_path) for n,g in d[d.panel==c['panel']].groupby("sigma")))
    msg+=["## Validasi dan keterbatasan",
          f"12 ranking lengkap terpilih memiliki 177 path gallery sah per putaran, peringkat berurutan dan jarak monoton. Top-1 cocok dengan query CSV. Pada 60 gallery yang ditampilkan, relevansi cocok dengan ID kelas. Galat maksimum cosine distance dibanding ekstraksi ulang: {abs(d.distance-d.recomputed).max():.3g} (toleransi 1e-10). Vektor dari piksel tampilan cocok dengan extract_features pada toleransi absolut 1e-12. Gallery memakai sigma 0. Label REL/NON dapat dibaca tanpa warna. Kasus dipilih bersyarat; prevalensi populasi tidak diestimasi dari panel.",
          "## Lingkungan dan keluaran",
          "Pembuatan 01/02/06, validasi dan pengarsipan: "+env+". Tahap 09D sebelumnya menggunakan Anaconda base. Untuk 01-09B historis, versi runtime per eksekusi tidak tercatat secara lengkap; environment saat ini tidak membuktikan versi historis.",
          "Setiap PNG baru diekspor dan dibuka untuk validasi pada 300 DPI. PDF untuk semua panel; SVG tambahan untuk diagram. Rincian sumber data, hash pilihan, parameter dan jarak berada di file CSV/JSON pendamping.",
          "\n".join("- "+x.relative_to(ROOT).as_posix() for x in sorted(PAPER.iterdir()) if x.is_file()),"## Isi arsip"]
    members=sorted({*ROOT.glob("src/**/*.py"),*PRO.rglob("*.csv"),*RES.glob("*.csv"),*(x for x in (RES/"figures").rglob("*") if x.is_file()),*ROOT.glob("docs/**/*.md"),report,ROOT/"README-09D2.md",req})
    assert all(x.suffix.lower() in {".py",".csv",".md",".txt",".json",".png",".svg",".pdf"} for x in members)
    assert not any(any(part.startswith(".") or part=="__pycache__" for part in x.relative_to(ROOT).parts) for x in members)
    msg+=["PCD_Batik_Nitik_Paper_Evidence_v01.zip; ukuran tepat dalam byte: SIZEFIELD. "+str(len(members))+" file. Struktur relatif:","\n".join("- "+x.relative_to(ROOT).as_posix() for x in members)]
    def write_report(n):
        report.write_text("\n\n".join(msg).replace("SIZEFIELD",f"{n:012d}")+"\n",encoding="utf8")
    def pack(z):
        with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as a:
            for f in members:
                a.write(f,f.relative_to(ROOT),compress_type=zipfile.ZIP_STORED if f==report else zipfile.ZIP_DEFLATED)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        z=Path(tmp)/ZIP.name
        write_report(0);pack(z);size=z.stat().st_size
        write_report(size);pack(z)
        assert z.stat().st_size==size
        with zipfile.ZipFile(z) as a:
            assert a.testzip() is None and a.namelist()==[f.relative_to(ROOT).as_posix() for f in members]
            assert a.read(report.relative_to(ROOT).as_posix())==report.read_bytes()
        z.rename(ZIP)
    print("Verified",ZIP.name,size,"bytes;",len(members),"files;",len(d),"gallery entries")
    for c in cases: print(c)

if __name__=="__main__":
    if ZIP.exists(): raise FileExistsError(ZIP)
    run()

