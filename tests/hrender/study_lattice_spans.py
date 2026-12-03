"""Test sparse optical reconstruction along integer screen lines without quantizing the optical kernel."""

import argparse
from pathlib import Path

import numpy as np

from analyze_surface_replay import read_beams, relative_l2
from run_fixed_budget_density import DIMENSIONS, PHOTON_COUNT, read_json, save_json, sha256
from study_shared_line_crossing import ELLIPSES, scene
from study_visible_cells import projected


# Primitive directions. A film pixel is on precisely one parallel line for each direction.
DIRECTIONS = ((1,0),(0,1),(1,1),(1,-1),(2,1),(2,-1),(1,2),(1,-2))
DIRECTION_SETS = {'horizontal':1, 'twoDirections':2, 'fourDirections':4, 'eightDirections':8}


def crossing_spans(shift,directions):
    height,width = 128,192
    yy,xx = np.indices((height,width))
    visible = (xx<138)|(xx>=143)
    output = np.zeros((height,width,3))
    spans = 0
    for d in directions:
        dx,dy = d
        # det(d,e)=1 gives (x,y)=t*d+k*e with integer line and along-line coordinates.
        e = np.array([0,1]) if dx==1 else np.array([-dy,0])
        assert dx*e[1]-dy*e[0]==1
        k = -dy*xx+dx*yy
        t = e[1]*xx-e[0]*yy
        delta = np.zeros((height,width,3,3))
        for channel,(center,major,minor,angle) in enumerate(ELLIPSES):
            cosine,sine = np.cos(angle),np.sin(angle)
            axes = np.array(((major*cosine,-minor*sine),(major*sine,minor*cosine)))
            widths = [np.linalg.norm(np.array([-q,p])@axes) for p,q in directions]
            if directions[np.argmin(widths)] != d:
                continue
            offset = np.asarray(center)+shift-.5
            inverse = np.linalg.inv(axes)
            along = inverse@d
            aa = along@along
            center_line = np.array([-dy,dx])@offset
            radius = min(widths)
            for line in range(int(np.ceil(center_line-radius)),int(np.floor(center_line+radius))+1):
                local = inverse@(e*line-offset)
                linear = along@local
                discriminant = linear**2+aa*(1.-local@local)
                if discriminant<=0:
                    continue
                extent = np.sqrt(discriminant)
                lo = int(np.ceil((-linear-extent)/aa))
                hi = int(np.floor((-linear+extent)/aa))
                # Cut spans at the independently defined receiver silhouette and occluder.
                points = np.sort(t[(k==line)&visible&(t>=lo)&(t<=hi)])
                if not len(points):
                    continue
                coeff = np.array((1.-local@local,-2.*linear,-aa))*(2./(np.pi*major*minor))
                for run in np.split(points,np.flatnonzero(np.diff(points)!=1)+1):
                    a = run[0]*np.array(d)+line*e
                    b = (run[-1]+1)*np.array(d)+line*e
                    delta[a[1],a[0],channel] += coeff
                    if 0<=b[0]<width and 0<=b[1]<height:
                        delta[b[1],b[0],channel] -= coeff
                    spans += 1
        # Independent prefixes along the selected lattice lines. Each ray samples
        # the full continuous ellipse at its true pixel centre.
        order = np.lexsort((t.ravel(),k.ravel()))
        groups = np.split(order,np.flatnonzero(np.diff(k.ravel()[order]))+1)
        for pixels in groups:
            coeff = np.cumsum(delta.reshape(-1,3,3)[pixels],axis=0)
            at = t.ravel()[pixels,None]
            output.reshape(-1,3)[pixels] += (coeff[:,:,2]*at+coeff[:,:,1])*at+coeff[:,:,0]
    return output,spans


def clipped_line_bounds(h,direction):
    # Perspective extremum of the disk, in the integer line coordinate k=-dy*x+dx*y.
    dx,dy = direction
    width,height = DIMENSIONS
    w = h[:,3]
    scalar = -dy*width*.5*h[:,0]-dx*height*.5*h[:,1]+(-dy*(width-1)+dx*(height-1))*.5*w
    center = scalar[:,2]/w[:,2]
    slope = scalar[:,:2]-center[:,None]*w[:,:2]
    denom = w[:,2]**2-np.sum(w[:,:2]**2,axis=1)
    shift = -np.sum(slope*w[:,:2],axis=1)/denom
    radius = np.sqrt(shift**2+np.sum(slope**2,axis=1)/denom)
    edge_x,edge_y = -dy*(width-1),dx*(height-1)
    lo = np.maximum(np.ceil(center+shift-radius),min(0,edge_x)+min(0,edge_y))
    hi = np.minimum(np.floor(center+shift+radius),max(0,edge_x)+max(0,edge_y))
    return lo.astype('i8'),hi.astype('i8')


def projected_lines(h,direction):
    lo,hi = clipped_line_bounds(h,direction)
    return np.maximum(0,hi-lo+1)


def sampled_line_check(h):
    # Independent projected boundary points check the signs, perspective and film clipping.
    angles = np.arange(8192)*2.*np.pi/8192
    disk = np.array([np.cos(angles),np.sin(angles),np.ones_like(angles)])
    clip = h@disk
    width,height = DIMENSIONS
    x = (clip[:,0]/clip[:,3]+1.)*width*.5-.5
    y = (1.-clip[:,1]/clip[:,3])*height*.5-.5
    corners = np.array(((0,0),(width-1,0),(0,height-1),(width-1,height-1)))
    exact_matches = 0
    for d in DIRECTIONS:
        p,q = d
        line = -q*x+p*y
        limits = corners@[-q,p]
        begin = np.maximum(np.ceil(line.min(axis=1)),limits.min())
        end = np.minimum(np.floor(line.max(axis=1)),limits.max())
        sampled = np.maximum(0,end-begin+1)
        predicted = projected_lines(h,d)
        if np.any(sampled>predicted):
            raise ValueError('Analytical bounds discard a projected optical boundary')
        exact_matches += int(np.count_nonzero(sampled==predicted))
    return dict(diskDirectionsTested=len(h)*len(DIRECTIONS),matches=exact_matches,samplesPerBoundary=len(angles))


def native_counts(folder):
    run = read_json(folder/'runtime.json')
    records = read_beams(folder,run)
    if run['sspmNearGuiding']['actualTotalRays']!=PHOTON_COUNT or run['photonMaxBounces']!=24:
        raise ValueError('Unexpected path budget for native chord counts')
    matrix = np.asarray(run['camera']['viewProjectionIndexedRows'])
    complete = in_film = 0
    totals = {name:0 for name in DIRECTION_SETS}
    width,height = DIMENSIONS
    tile = 32
    nx,ny = (width+tile-1)//tile,(height+tile-1)//tile
    # Mark the union of conservative disk bounding rectangles per traversal direction.
    # The final row and column hold the exclusive upper-edge events.
    coverage = {name:np.zeros((n,ny+1,nx+1),dtype='i8') for name,n in DIRECTION_SETS.items()}
    checked = None
    for begin in range(0,len(records),32768):
        h = projected(records[begin:begin+32768],matrix)
        usable = np.ones(len(h),dtype=bool)
        for clip in (h[:,3],h[:,2],h[:,3]-h[:,2]):
            usable &= clip[:,2]>np.linalg.norm(clip[:,:2],axis=1)
        h = h[usable]
        complete += len(h)
        if checked is None and len(h):
            checked = sampled_line_check(h[np.linspace(0,len(h)-1,min(64,len(h)),dtype=int)])
        counts = np.stack([projected_lines(h,d) for d in DIRECTIONS],axis=1)
        overlap = (counts[:,0]>0)&(counts[:,1]>0)
        h,counts = h[overlap],counts[overlap]
        in_film += len(counts)
        y0,y1 = clipped_line_bounds(h,(1,0))
        neg_x1,neg_x0 = clipped_line_bounds(h,(0,1))
        left,right = (-neg_x0)//tile,(-neg_x1)//tile+1
        top,bottom = y0//tile,y1//tile+1
        for name,n in DIRECTION_SETS.items():
            chosen = counts[:,:n].argmin(axis=1)
            lines = counts[np.arange(len(counts)),chosen]
            totals[name] += int(lines.sum())
            keep = lines>0
            for x,y,sign in ((left,top,1),(right,top,-1),(left,bottom,-1),(right,bottom,1)):
                np.add.at(coverage[name],(chosen[keep],y[keep],x[keep]),sign)
    tile_area = np.minimum(tile,height-np.arange(ny)*tile)[:,None]*np.minimum(tile,width-np.arange(nx)*tile)
    scheduled = {}
    for name,deltas in coverage.items():
        hit = deltas.cumsum(axis=1).cumsum(axis=2)[:,:ny,:nx]>0
        scheduled[name] = dict(fullFilmPixels=DIRECTION_SETS[name]*width*height,
                               boundingTilePixels=int(np.sum(hit*tile_area)),tileWidth=tile)
    return dict(inputRecords=len(records),wholeDisksInClip=complete,filmBoundsWithRowsAndColumns=in_film,
                candidateLineCounts=totals,possiblePrefixWork=scheduled,
                boundaryCheck=checked,
                beamFileSha256=sha256(folder/'surface-replay-beams.bin'),
                inputFingerprint=run['surfaceBoundary']['causticScanline']['inputFingerprint'])


def study(native):
    truth,moved = scene(0,0.),scene(0,.4)
    examples = {}
    for count in DIRECTION_SETS.values():
        first,spans = crossing_spans(0.,DIRECTIONS[:count])
        second,_ = crossing_spans(.4,DIRECTIONS[:count])
        error = relative_l2(first,truth)
        motion_error = float(np.linalg.norm(second-first-(moved-truth))/np.linalg.norm(truth))
        if error>1e-9 or motion_error>1e-9:
            raise ValueError('Lattice range reconstruction does not reproduce the continuous optical kernel')
        examples[count] = dict(rgbRelativeL2=error,subpixelMotionResidual=motion_error,nonemptyVisibleSpans=spans,
                               crossingRGB=first[64,96].tolist(),offscreenMassRatio=float(first[:,:,2].sum()/truth[:,:,2].sum()))
    return dict(synthetic=examples,positiveReferenceChannelPixels=int(np.count_nonzero(truth)),
                nativeNear=native_counts(native),scope='CPU reconstruction on an affine film plus native perspective line counts')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_json(args.output,study(args.native_input))
