"""Check six-coefficient screen cells against independent world-space ray/disk intersections."""

import argparse
from pathlib import Path
import subprocess

import numpy as np

from analyze_surface_replay import exr, read_beams
from run_caustic_scanline import command, fixture
from run_fixed_budget_density import DIMENSIONS, RUNTIME, read_json, save_json, sha256
from run_surface_replay import CHANNELS
from surface_replay_kernel import BEAM


def homogeneous(points, size):
    return np.column_stack((points / size * [2., -2.] + [-1., 1.], np.ones(len(points))))


def projected(records, matrix):
    axes = np.stack([records['major'], records['minor'], records['center']], axis=-1).astype('f8')
    h = matrix[:, :3] @ axes
    h[:, :, 2] += matrix[:, 3]
    return h


def capture(folder):
    folder.mkdir(parents=True, exist_ok=False)
    scene, focal = fixture('near', folder)
    cmd = command(scene, focal, 'density-filtered', 1., 1337, 'near')
    cmd += ['--headless', '--frames', '1', '--game-statistics-mode', '1', '--capture-dir', str(folder),
            '--capture-no-raw', '--capture-channels', ','.join(CHANNELS), '--surface-replay-inputs',
            '--report', str(folder/'runtime.json')]
    save_json(folder/'command.json', cmd)
    with (folder/'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True)


def measure(records, matrix, eye, size, patches):
    h = projected(records, matrix)
    # Store the dual projected coordinates obtained by inverting [major minor center].
    film = h[:, [0, 1, 3], :]
    usable = np.abs(np.linalg.det(film)) > 1e-16
    inv = np.zeros_like(film)
    inv[usable] = np.linalg.inv(film[usable])
    rays = np.linalg.inv(matrix[[0, 1, 3], :3])
    tested = {'referencePairs': 0, 'tileBeamPairs': 0, 'positiveSamplesPruned': 0,
              'rootInteriors': 0, 'leafInteriors': 0, 'boundaryPairs': 0,
              'maskedPositiveSamples': 0, 'positiveSamples': 0, 'crossingPixels': 0,
              'newZeroPixels': 0, 'falsePositivePixels': 0}
    error_sq = ref_sq = peak_error = 0.

    def metric(a, b):
        return a[2]*b[2]-a[:2]@b[:2]

    for origin, owners, normals, positions in patches:
        iy, ix = np.indices((32, 32))
        pixels = origin + .5 + np.column_stack((ix.ravel(), iy.ravel()))
        ndc = homogeneous(pixels, size)
        center = homogeneous((origin+16.)[None], size)[0]
        direction = ndc @ rays.T
        ref = np.zeros((1024, 3))
        rebuilt = np.zeros_like(ref)
        overlap = np.zeros(1024, int)
        interiors = {}
        corners = [0, 31, 992, 1023]
        at_corners = inv @ ndc[corners].T
        # Only the candidate uses this projection-based interval rejection.
        lo, hi = at_corners.min(axis=2), at_corners.max(axis=2)
        minabs = np.maximum(0., np.maximum(lo[:, :2], -hi[:, :2]))
        plausible = usable & (hi[:, 2] > 0.) & (np.linalg.norm(minabs, axis=1) <= hi[:, 2])
        for i in np.flatnonzero(np.isin(records['owner'], owners)):
            b = records[i]
            major, minor, source, n = [b[key].astype('f8') for key in ('major','minor','center','normal')]
            visible = (owners == b['owner']) & np.all(normals == n, axis=1)
            if positions is not None:
                visible &= np.abs((positions-source) @ n) < 2e-5
            if not np.any(visible):
                continue
            tested['referencePairs'] += 1
            # The two stored float axes define the actual rasterized plane. Its rounded
            # receiver normal is the visibility key and can differ by several ulps.
            axis_normal = np.cross(major,minor)
            area = np.linalg.norm(axis_normal)
            if not np.isfinite(area) or area <= 1e-20:
                continue
            denominator = direction @ axis_normal
            t = np.divide((source-eye)@axis_normal, denominator, out=np.zeros(1024), where=denominator != 0.)
            hit = eye+t[:, None]*direction
            dual = np.stack((np.cross(minor,axis_normal), np.cross(axis_normal,major))) / (area*area)
            uv = (hit-source) @ dual.T
            z = hit@matrix[2,:3]+matrix[2,3]
            w = hit@matrix[3,:3]+matrix[3,3]
            point = np.where((t>0)&(z>=0)&(z<=w), np.maximum(0., 1.-np.einsum('ij,ij->i',uv,uv)), 0.)
            density = (2./np.pi)*b['flux'].astype('f8')/area
            tested['maskedPositiveSamples'] += int(np.count_nonzero((point>0)&~visible))
            point = np.where(visible, point, 0.)
            ref += point[:, None]*density
            overlap += point>0.
            if not plausible[i]:
                tested['positiveSamplesPruned'] += int(np.count_nonzero(point))
                continue
            tested['tileBeamPairs'] += 1
            proj = ndc @ inv[i].T
            clip_z = proj @ h[i,2]
            active = (proj[:,2]>0) & (np.einsum('ij,ij->i',proj[:,:2],proj[:,:2])<proj[:,2]**2)
            active &= (clip_z>=0.) & (clip_z<=1.)
            dx = inv[i,:,0]*(2./size[0])
            dy = inv[i,:,1]*(-2./size[1])

            def cell(indices, side):
                bounds = indices[[0, side-1, -side, -1]]
                if np.all(active[bounds]) and np.all(visible[indices]):
                    tested['rootInteriors' if side==32 else 'leafInteriors'] += 1
                    mid = pixels[indices].mean(axis=0)
                    hv = inv[i] @ center if side==32 else inv[i] @ homogeneous(mid[None], size)[0]
                    v, sx, sy = hv/hv[2], dx/hv[2], dy/hv[2]
                    q = np.array([metric(v,v), 2.*metric(v,sx), 2.*metric(v,sy), metric(sx,sx),
                                  2.*metric(sx,sy), metric(sy,sy)])
                    key = (indices[0], side)
                    if key not in interiors:
                        interiors[key] = (indices, mid, n, np.zeros((6, 3)))
                    interiors[key][3][:] += q[:,None]*density
                    return
                elif side==32:
                    grid = indices.reshape(32,32)
                    for row in range(0,32,8):
                        for col in range(0,32,8):
                            subset = grid[row:row+8,col:col+8].ravel()
                            if np.any(active[subset] & visible[subset]):
                                cell(subset,8)
                    return
                else:
                    tested['boundaryPairs'] += 1
                    indices = indices[active[indices] & visible[indices]]
                    coords = proj[indices,:2] / proj[indices,2,None]
                    weight = 1.-np.einsum('ij,ij->i',coords,coords)
                rebuilt[indices] += weight[:,None]*density
            cell(np.arange(1024),32)
        for indices, mid, n, coefficients in interiors.values():
            x, y = (pixels[indices]-mid).T
            terms = np.column_stack((np.ones(len(x)), x, y, x*x, x*y, y*y))
            center_den = (homogeneous(mid[None], size) @ rays.T @ n).item()
            ratio = center_den / (direction[indices] @ n)
            rebuilt[indices] += (terms @ coefficients) * ratio[:,None]**2
        lit = ref.max(axis=1)>0.
        tested['positiveSamples'] += int(lit.sum())
        tested['crossingPixels'] += int(np.count_nonzero(overlap>1))
        tested['newZeroPixels'] += int(np.count_nonzero(lit & (rebuilt.max(axis=1)<=0.)))
        tested['falsePositivePixels'] += int(np.count_nonzero(~lit & (rebuilt.max(axis=1)>0.)))
        if not (np.isfinite(ref).all() and np.isfinite(rebuilt).all()):
            raise ValueError(f'Nonfinite flux at patch origin {origin}')
        delta = rebuilt-ref
        error_sq += np.sum(delta*delta)
        ref_sq += np.sum(ref*ref)
        peak_error = max(peak_error, float(np.max(np.abs(delta))))
    tested.update(rgbRelativeL2=float(np.sqrt(error_sq/max(ref_sq,1e-40))), maxAbsRadianceError=peak_error)
    if (not tested['positiveSamples'] or not tested['boundaryPairs'] or tested['positiveSamplesPruned'] or
            tested['newZeroPixels'] or tested['falsePositivePixels'] or tested['rgbRelativeL2']>1e-7):
        raise ValueError(f'Cell integral failed: {tested}')
    return tested


def synthetic():
    size = np.array([128,128])
    matrix = np.array([[1.,0,0,0], [0,1.,0,0], [0,0,2.,-2.], [0,0,1.,0]])
    records = np.zeros(7,dtype=BEAM)
    records['center'] = [[0,0,1.1],[0,0,1.9],[1.8,0,1.4],[0,0,1.5],[0,0,1.5],[.03,.04,1.5],[0,0,1.5]]
    records['major'] = [[.9,.5,.5],[.9,-.5,.5],[2.,.05,.25],[0,.9,0],[-.9,0,0],[0,.85,0],[.63,0,0]]
    records['minor'] = [[-.4,.7,.02],[.4,.7,.02],[-.03,.6,.02],[.05,0,0],[0,.06,0],[.95,0,0],[0,.65,0]]
    normal = np.cross(records['major'],records['minor'])
    records['normal'] = normal/np.linalg.norm(normal,axis=1)[:,None]
    records['flux'] = [[1,.4,.2],[.2,.3,1],[.1,1,.3],[.1,.2,1],[1,.2,.1],[.1,1,.2],[2,0,1]]
    records['owner'] = [0,1,2,3,3,3,3]
    patches = []
    for i in range(4):
        for x in (0,32,64,96):
            for y in (32,64):
                owners = np.full(1024,i)
                if x==64:
                    owners[np.arange(1024)%32>20] = 99
                normals = np.tile(records['normal'][i],(1024,1))
                if i == 3 and x == 32:
                    normals[:512] *= -1  # Two opposing receiver faces share the same instance.
                patches.append((np.array([x,y]),owners,normals,None))
    return measure(records,matrix,np.zeros(3),size,patches)


def audit(folder):
    report=read_json(folder/'runtime.json')
    records=read_beams(folder,report)
    if report['sspmNearGuiding']['actualTotalRays']!=2600000 or report['photonMaxBounces']!=24:
        raise ValueError('Unexpected transport budget')
    camera=report['camera']
    matrix=np.array(camera['viewProjectionIndexedRows'])
    h=projected(records,matrix)
    plane=h[:,[3,2,3],:].copy()
    plane[:,2,:]-=h[:,2,:]
    quad=np.any(plane[:,:,2]<=np.abs(plane[:,:,:2]).sum(axis=2),axis=1)
    disk=plane[:,:,2]<=np.linalg.norm(plane[:,:,:2],axis=2)
    size=np.array(DIMENSIONS)
    owner=np.memmap(folder/'sspmTerminalSurface.bin',mode='r',dtype='<u4',shape=(size[1],size[0],2))[:,:,0]
    normal=exr(folder/'sspmTerminalNormal.exr','RGBA')
    pos=exr(folder/'gDiffuseDepth.exr')
    patches=[]
    for y in (96,320,576,864,992):
        for x in (160,448,704,960,1216,1504,1760):
            sl=np.s_[y:y+32,x:x+32]
            ids=owner[sl].copy()
            ids[normal[sl][:,:,3]<=0.]=0xffffffff
            patches.append((np.array([x,y]),ids.ravel(),normal[sl][:,:,:3].reshape(-1,3),pos[sl].reshape(-1,3)))
    optical_center=np.linalg.solve(matrix[[0,1,3],:3],-matrix[[0,1,3],3])
    result=measure(records[quad],matrix,optical_center,size,patches)
    result.update(patches=len(patches),records=len(records),quadClip=int(quad.sum()),diskClip=int(disk.any(axis=1).sum()),
                  diskEyeNearFar=disk.sum(axis=0).tolist(),inputFingerprint=report['surfaceBoundary']['causticScanline']['inputFingerprint'],
                  reportedEyeOffset=float(np.linalg.norm(optical_center-camera['position'])),
                  recordFileSha256=sha256(folder/'surface-replay-beams.bin'))
    return {'nativeNear':result,'syntheticNearFarOffscreenAndOcclusion':synthetic()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--capture', action='store_true', help='Render a new native near-camera capture in --input.')
    args=parser.parse_args()
    if args.capture:
        capture(args.input.resolve())
    save_json(args.output,audit(args.input))
