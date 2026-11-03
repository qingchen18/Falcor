"""阶段 C 的同预算 B/C 验收；独立样本只在 CPU 评价时取平均。"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from run_adaptive_guiding import fixture, flags, verify, REFERENCE
from run_surface_boundary_c2 import clear_rolling
from run_surface_flux_c1 import ROOT, RUNTIME, SEEDS, rgba, run, save, sha


Y = np.array([.2126, .7152, .0722])
BUDGET = 2600000
RECTS = {"boxFront": (408, 690, 792, 946), "boxSide": (1032, 512, 1224, 928),
         "wall": (1416, 296, 1768, 840)}
COMPONENTS = {"both": [], "caustic": ["--caustic-only"], "direct": ["--global-only", "--game-global-component", "1"]}


def scene(out, name):
    if name == "interior":
        return fixture(out, name, (.5889,.6083,.715), (-.1203,.625,.0102), up=(-.0007,1.,-.0007))
    if name == "contact":
        return fixture(out, name, (.33,.30,.75), (-.43,.08,-.18))
    if name == "front":
        return fixture(out, name, (0,.9909,6.199), (0,.990944,0))
    if name == "wallClose":
        return fixture(out, name, (0,.9909,-.6087), (0,.9909,-1.6087))
    return fixture(out, name, (0,.5,0), (0,0,0), ROOT/"tests/hrender/fixtures/SurfaceArrivalFlat.pyscene", up=(0,0,-1))


def options(variant):
    return [*flags("B"), *(["--game-surface-global"] if variant == "C" else [])]


def check(report, variant):
    verify(report, "B")
    assert report["surfaceBoundary"]["surfaceGlobal"] == report["gameS2"]["surfaceGlobal"] == (variant == "C")
    assert not report["referenceFilmMean"]["enabled"]
    if variant == "C": assert report["surfaceBoundary"]["surfaceGlobalPageBytes"] == 262144


def region_masks(out, location):
    report, temp = run(out, "geometry-"+location, scene=scene(out,location), extra=options("B"),
                       channels=["sspmTerminalSurface","sspmTerminalNormal","gPosW","gPathInfo"])
    check(report, "B")
    instance = np.fromfile(temp/"sspmTerminalSurface.bin","<u4").reshape(1080,1920,2)[...,0]
    n = rgba(temp/"sspmTerminalNormal.exr")[...,:3]
    pos = rgba(temp/"gPosW.exr")
    valid = (pos[...,3]>.5) & (rgba(temp/"gPathInfo.exr")[...,0]==1)
    masks = {}
    if location == "interior":
        for name,(x,y,r,b) in RECTS.items():
            mask=np.zeros_like(valid); mask[y:b,x:r]=True
            assert valid[mask].all() and len(np.unique(instance[mask]))==1
            masks[name]=mask
        # Both image axes, both sides of the edge, excluding the other walls of the room.
        box=valid & (instance==6)
        edge=np.zeros_like(valid)
        for dy,dx in [(1,0),(0,1)]:
            other=np.roll(n,(dy,dx),axis=(0,1)); neighbor=np.roll(box,(dy,dx),axis=(0,1))
            hit=(box|neighbor)&((instance!=np.roll(instance,(dy,dx),axis=(0,1)))|(np.sum(n*other,axis=-1)<.98))
            edge|=hit|np.roll(hit,(-dy,-dx),axis=(0,1))
        for _ in range(3): edge=dilate(edge)
        window=np.zeros_like(valid);window[400:1040,312:1290]=True
        masks["edge"]=edge&window&valid
    elif location == "wallClose":
        window=np.zeros_like(valid);window[440:760,880:1200]=True
        masks["backWall"]=window&(pos[...,3]>.5)&(instance==2)&(n[...,2]>.99)&(np.abs(pos[...,2]+1)<.0005)
    else:
        floor=valid&(n[...,1]>.99)&(np.abs(pos[...,1])<.0005)
        box=valid&(instance==6)
        footprint=box.copy()
        for _ in range(16): footprint=dilate(footprint)
        masks["floorContact"]=floor&footprint
        masks["floorOutsideContact"]=floor&~footprint
    for name,mask in masks.items(): assert mask.sum()>250, (location,name,int(mask.sum()))
    clear_rolling(out)
    return masks


def dilate(mask):
    result=mask.copy()
    result[1:]|=mask[:-1]; result[:-1]|=mask[1:]; result[:,1:]|=mask[:,:-1]; result[:,:-1]|=mask[:,1:]
    return result


def samples(out, location, variant, seeds, budget, masks, label, component="both"):
    values={k:[] for k in masks}
    for start in range(0,len(seeds),4):
        batch=seeds[start:start+4]
        extra=[*options(variant),*COMPONENTS[component],"--game-evidence-seeds",",".join(map(str,batch))]
        if len(batch)>1: extra+=["--capture-frames",",".join(map(str,range(1,len(batch))))]
        report,temp=run(out,f"{location}-{label}-{start}",scene=scene(out,location),photons=budget,frames=len(batch),extra=extra)
        check(report,variant)
        for i in range(len(batch)):
            folder=temp if i+1==len(batch) else temp/f"frame-{i+1}"
            rgb=rgba(folder/"finalOutput.exr")[...,:3]
            assert np.isfinite(rgb).all() and rgb.min()>=0
            for k,mask in masks.items(): values[k].append(rgb[mask])
            if component=="both" and start+i==0 and budget==BUDGET:
                with Image.open(folder/"desktop-preview.png") as image:
                    image.convert("RGB").save(out/f"{location}-{variant}.jpg",quality=95,subsampling=0)
        clear_rolling(out)
    return {k:np.stack(v) for k,v in values.items()}


def metrics(rgb, reference):
    rgb=rgb.astype("f8"); y=rgb@Y; rg=rgb[...,0]-rgb[...,1]
    truth=reference.mean(axis=0,dtype="f8")
    return {"pixels":rgb.shape[1],"meanY":float(y.mean()),"meanRGB":rgb.mean(axis=(0,1)).tolist(),
            "sigmaRG":float(np.sqrt(rg.var(axis=0,ddof=1).mean())),"sigmaY":float(np.sqrt(y.var(axis=0,ddof=1).mean())),
            "rmsRG":float(np.sqrt(((rg-(truth[...,0]-truth[...,1]))**2).mean())),
            "rmsY":float(np.sqrt(((y-truth@Y)**2).mean())),"referenceY":float((truth@Y).mean()),
            "zeroFraction":float((rgb.max(axis=-1)<=1e-8).mean())}


def quality(out, location):
    masks=region_masks(out,location)
    reference=samples(out,location,"B",REFERENCE,4*BUDGET,masks,"reference")
    seeds=SEEDS if location=="interior" else SEEDS[:4]
    results={}
    for variant in "BC":
        data=samples(out,location,variant,seeds,BUDGET,masks,variant)
        results[variant]={k:metrics(a,reference[k]) for k,a in data.items()}
    save(out/(location+"-quality.json"),results)
    if location=="interior":
        b=samples(out,location,"B",seeds[:2],BUDGET,masks,"B-caustic","caustic")
        c=samples(out,location,"C",seeds[:2],BUDGET,masks,"C-caustic","caustic")
        diffs={k:float(np.max(np.abs(b[k]-c[k]))) for k in masks}
        save(out/"caustic-parity.json",diffs)
        assert max(diffs.values()) < 1e-4, diffs
        for key in RECTS: assert results["C"][key]["rmsRG"]<results["B"][key]["rmsRG"]


def direct(out):
    result={}
    for variant in "BC":
        report,temp=run(out,"direct-plane-"+variant,scene=scene(out,"flat"),extra=[*options(variant),*COMPONENTS["direct"]],
                        channels=["gPosW","finalOutput"])
        check(report,variant)
        p=rgba(temp/"gPosW.exr")[320:760,640:1280,:3].astype("f8")
        rgb=rgba(temp/"finalOutput.exr")[320:760,640:1280,:3]
        dist=np.linalg.norm(np.array([0,2,0])-p,axis=-1)
        target=(2/dist**3)[...,None]*np.array([16,12,8])*np.array([.6,.4,.2])/np.pi
        ratio=rgb.mean(axis=(0,1),dtype="f8")/target.mean(axis=(0,1))
        result[variant]=ratio.tolist()
        clear_rolling(out)
    save(out/"analytic-direct.json",result)
    for ratios in result.values(): assert np.max(np.abs(np.asarray(ratios)-1)) < .04, result


def timing(out):
    result={}
    for loc in ["interior","front"]:
        grouped={"B":[],"C":[]}
        for i,v in enumerate("BCCB"):
            rep,_=run(out,f"perf-{loc}-{i}",scene=scene(out,loc),frames=120,capture=False,
                      extra=[*options(v),"--profile-gpu","--benchmark-warmup","32"])
            check(rep,v)
            rows=[r["pipelineGpuMs"] for r in rep["performance"]["timingFrames"] if r["frame"]>32]
            assert len(rows)==88
            grouped[v].append(rows)
        result[loc]={v:{"count":int(np.size(a)),"p50":float(np.median(a)),"p95":float(np.quantile(a,.95)),
                         "runP50":[float(np.median(i)) for i in a]} for v,a in grouped.items()}
        save(out/"timing.json",result)

def reproject(anchors, positions, color, matrix):
    clip=anchors@matrix.T
    uv=(clip[:,:2]/clip[:,3,None])*np.array([.5,-.5])+.5
    pixel=uv*np.array([1920,1080])-.5
    xy=np.floor(pixel).astype(int); f=pixel-xy
    valid=(clip[:,3]>0)&(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<1919)&(xy[:,1]<1079)
    xy=np.clip(xy,[0,0],[1918,1078])
    value=np.zeros((len(anchors),3))
    for dy in [0,1]:
        for dx in [0,1]:
            x=xy[:,0]+dx;y=xy[:,1]+dy
            hit=positions[y,x]
            valid &= (hit[:,3]>.5)&(np.linalg.norm(hit[:,:3]-anchors[:,:3],axis=1)<.006)
            w=(f[:,0] if dx else 1-f[:,0])*(f[:,1] if dy else 1-f[:,1])
            value+=w[:,None]*color[y,x]
    value[~valid]=np.nan
    return value


def motion(out, selected):
    previous=out/"motion.json"
    result=json.loads(previous.read_text(encoding="utf-8")) if selected and previous.exists() else {}
    frames=[1,17,33,49,57,65]
    for path,steps in [("strafe",["--camera-step-x",".003","--camera-step-z","-.005"]),
                       ("yaw",["--camera-step-yaw",".0017"]),("approach",["--camera-step-z","-.055"])]:
        if selected and path not in selected: continue
        view=scene(out,"interior") if path!="approach" else fixture(out,"approach",(0,.82,3.45),(0,.82,2.45))
        for v in "BC":
            report,temp=run(out,f"move-{path}-{v}",scene=view,frames=65,channels=["finalOutput","gPosW"],
                            extra=[*options(v),*steps,"--camera-motion-end-frame","49","--game-roi-series",
                                   "--capture-frames",",".join(map(str,frames[:-1]))])
            check(report,v)
            anchors={}; values={}; camera=[]
            for frame in frames:
                folder=temp if frame==65 else temp/f"frame-{frame}"
                rgb=rgba(folder/"finalOutput.exr")[...,:3]
                pos=rgba(folder/"gPosW.exr")
                snap=report if frame==65 else json.loads((folder/"result.json").read_text(encoding="utf-8"))
                mat=np.asarray(snap["camera"]["viewProjectionIndexedRows"])
                camera.append(snap["camera"])
                if frame==1:
                    if path=="approach":
                        sampled=pos[::3,::3]
                        mask=(sampled[...,3]>.5)&(np.abs(sampled[...,2]+1)<.0001)&(np.abs(sampled[...,0])<.12)&(np.abs(sampled[...,1]-.82)<.10)
                        anchors={"wall":sampled[mask].copy()}
                    else:
                        anchors={k:pos[y:b:6,x:r:6].reshape(-1,4).copy() for k,(x,y,r,b) in RECTS.items()}
                    for a in anchors.values(): a[:,3]=1
                    values={k:[] for k in anchors}
                for k,a in anchors.items(): values[k].append(reproject(a,pos,rgb,mat))
                if frame==33 and v=="C":
                    with Image.open(folder/"desktop-preview.png") as image:
                        image.convert("RGB").save(out/f"motion-{path}.jpg",quality=92)
            assert not np.allclose(camera[0]["viewProjectionIndexedRows"],camera[3]["viewProjectionIndexedRows"])
            assert np.allclose(camera[3]["viewProjectionIndexedRows"],camera[-1]["viewProjectionIndexedRows"])
            regions={}
            for k,series in values.items():
                a=np.stack(series);a=a[:,np.isfinite(a).all(axis=(0,2))]
                assert a.shape[1]>64,(path,k,a.shape)
                rg=a[...,0]-a[...,1]; y=a@Y
                regions[k]={"visibleWorldAnchors":a.shape[1],"meanY":y.mean(axis=1).tolist(),
                            "movingRmsRG":float(np.sqrt(np.mean(np.diff(rg[:4],axis=0)**2))),
                            "movingRmsY":float(np.sqrt(np.mean(np.diff(y[:4],axis=0)**2))),
                            "stoppedMaxRGB":float(np.max(np.abs(a[-1]-a[-2])))}
            rows=np.stack([row["values"] for row in report["photonRoiFrames"]])
            assert len(rows)==65 and np.isfinite(rows).all()
            result[path+"-"+v]={"frames":65,"snapshotFrames":frames,"endPosition":camera[-1]["position"],
                                "endTarget":camera[-1]["target"],"regions":regions,
                                "stoppedScreenMaxRGB":float(np.abs(np.diff(rows[49:],axis=0)).max())}
            save(out/"motion.json",result)
            # Each saved HDR/geometry frame has already been reduced to its matched world samples.
            clear_rolling(out)
            del report["photonRoiFrames"]
            save(out/f"move-{path}-{v}"/"result.json",report)


def windows(out):
    launchers = {"B": ROOT/"历史启动入口"/"10-B-可变光子引导.bat", "C": ROOT/"启动HRender-最新版.bat"}
    rounds = {"B":[],"C":[]}
    for i,variant in enumerate("BCCB"):
        path = out/f"window-{i}-{variant}.json"
        with (out/f"window-{i}-{variant}.log").open("w", encoding="utf-8") as log:
            subprocess.run(["cmd.exe","/d","/c",str(launchers[variant]),"-FrameLimit","128","-Report",str(path)],
                           cwd=out, input=b"\n", stdout=log, stderr=subprocess.STDOUT, timeout=150, check=True)
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        check(report, variant)
        assert report["success"] and report["frames"]==128 and report["width"]==1920 and report["height"]==1080
        assert report["photonCount"]==BUDGET and report["photonMaxBounces"]==10
        assert not any((report["denoise"],report["vrEnabled"],report["photonNoiseReduction"]["radianceHistory"]))
        ms = [r["appFrameMs"] for r in report["performance"]["appFrameIntervals"] if r["completedFrame"]>32]
        assert len(ms)>=90
        rounds[variant].append(ms)
    result = {v:{"count":int(np.size(r)),"p50":float(np.median(r)),"p95":float(np.quantile(r,.95)),
                 "runP50":[float(np.median(ms)) for ms in r]} for v,r in rounds.items()}
    save(out/"window-ms.json", result)


def lifecycle(out):
    report,_=run(out,"lifecycle-C",scene=scene(out,"interior"),frames=6,capture=False,
                 extra=[*options("C"),"--exercise-lifecycle"])
    check(report,"C")
    assert report["lifecycleCompleted"] and report["sceneLoads"]>=2
    save(out/"lifecycle.json",{k:report[k] for k in ("width","height","sceneLoads","resizeEvents","lifecycleCompleted")})


def summarize(out):
    def read(stem):
        return json.loads((out/(stem+".json")).read_text(encoding="utf-8-sig"))
    interior, contact, close = read("interior-quality"), read("contact-quality"), read("wallClose-quality")
    for result in [interior,contact,close]:
        for name, old in result["B"].items():
            new = result["C"][name]
            assert abs(new["meanY"]/old["meanY"]-1)<.02
            assert new["zeroFraction"]<=old["zeroFraction"]+1e-5
            if name in ["edge","floorContact"]:
                assert new["rmsY"]<=old["rmsY"]*1.03
            if name in RECTS or name=="backWall":
                assert new["sigmaRG"]<old["sigmaRG"] and new["rmsRG"]<old["rmsRG"]
    screenshot = read("interior-C-0/result")
    movement = read("motion")
    identity = ["Source/HRender/Passes/SSPM.cpp","Source/HRender/Passes/SSPM.h","Source/HRender/App/HRenderApp.cpp",
                "Source/HRender/App/HRenderApp.h","tools/run-sspm-game.ps1","启动HRender-最新版.bat"]
    identity += ["Source/HRender/Shaders/SSPM/"+s for s in ["SurfaceGlobal.cs.slang","BoundaryDensity.cs.slang",
                 "Generate.rt.slang","PostProcess.cs.slang","Boundary.slangh","BoundaryTag.cs.slang","NearGuide.slangh","NearGuideCDF.cs.slang"]]
    for path in ["strafe","yaw","approach"]:
        for key,region in movement[path+"-C"]["regions"].items():
            assert region["visibleWorldAnchors"]==movement[path+"-B"]["regions"][key]["visibleWorldAnchors"]
    save(out/"measurements.json",{
        "stage":"C / surface Global", "date":"2026-11-03", "adapter":screenshot["adapter"],
        "resolution":[1920,1080],"emittedPathsPerFrame":BUDGET,"maxBounces":10,
        "pilotPaths":screenshot["sspmNearGuiding"]["pilotRays"],"mainPaths":screenshot["sspmNearGuiding"]["mainRays"],
        "extraGpuBufferBytes":screenshot["surfaceBoundary"]["surfaceGlobalPageBytes"],
        "camera":screenshot["camera"],"linearColorMeasurements":True,
        "singleFrame":True,"nrd":False,"imageDenoising":False,"radianceHistory":False,"vr":False,
        "interiorRectanglesXYXY":RECTS,"testSeeds":SEEDS,"floorSeeds":SEEDS[:4],"referenceSeeds":REFERENCE,
        "reference":"4 independent B frames at 10.4M paths/frame averaged on CPU only. Same-estimator reference.",
        "interior":interior,"contact":contact,"wallClose":close,
        "lifecycle":read("lifecycle"),"directPlaneChannelRatioToAnalytic":read("analytic-direct"),
        "causticOnlyMaxAbsDifference":read("caustic-parity"),"motion":movement,
        "motionScope":"Same visible world points, sampled at frames 1,17,33,49 in motion, and 57,65 at rest. Fixed photon sequence; no radiance history.",
        "pipelineGpuMs":read("timing"),"windowMs":read("window-ms"),"executableSHA256":sha(RUNTIME/"HRenderNew.exe"),
        "sourceSHA256":{f:sha(ROOT/f) for f in identity},
        "timingScope":"GPU pass sums, B/C/C/B, 32 warmup + 88 measured frames per run, no capture. BAT window intervals are measured in separate unprofiled B/C/C/B runs and exclude the first 32 frames."})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--phase",choices=["interior","contact","wallClose","direct","timing","motion","window","lifecycle","summary"],required=True)
    parser.add_argument("--motion-path",choices=["strafe","yaw","approach"],nargs="+",help="Run only the selected tracks; retain other recorded tracks.")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if args.phase in ["interior","contact","wallClose"]: quality(args.output,args.phase)
    elif args.phase=="direct": direct(args.output)
    elif args.phase=="motion": motion(args.output,args.motion_path)
    elif args.phase=="window": windows(args.output)
    elif args.phase=="lifecycle": lifecycle(args.output)
    elif args.phase=="summary": summarize(args.output)
    else: timing(args.output)
