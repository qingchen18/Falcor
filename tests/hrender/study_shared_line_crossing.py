"""A thin crossing, an off-screen center and an occluder for the common film-basis experiment."""

import argparse
from pathlib import Path

import numpy as np

from run_fixed_budget_density import save_json


ELLIPSES = (((96,64),59,2.8,.24),((96,64),48,2.5,-.48),((-6,92),60,3.2,-.21))


def bilinear(nodes, x, y):
    h, w = nodes.shape
    x, y = np.clip(x,0,w-1), np.clip(y,0,h-1)
    ix, iy = x.astype(int), y.astype(int)
    fx, fy = x-ix, y-iy
    nx, ny = np.minimum(ix+1,w-1), np.minimum(iy+1,h-1)
    return (1-fy)*((1-fx)*nodes[iy,ix]+fx*nodes[iy,nx])+fy*((1-fx)*nodes[ny,ix]+fx*nodes[ny,nx])


def footprint(x, y, center, direction, a, b, count):
    dx, dy = x+.5-center[0], y+.5-center[1]
    u,v = direction
    exact = np.maximum(0.,1-((dx*u+dy*v)/a)**2-((dy*u-dx*v)/b)**2)*2/(np.pi*a*b)
    if count == 0:
        return exact
    theta = np.arange(1,count+1)*np.pi/(count+1)
    t = np.sqrt(a*a-b*b)*np.cos(theta)
    mass = 8*np.sin(theta)**4/(3*(count+1))
    width = np.clip(b/np.sqrt(2.),2,64)
    low = 2**int(np.log2(width))
    upper = ((width/low)**2-1)/3
    image = np.zeros_like(x,dtype=float)
    for stride, share in ((low,1-upper),(min(64,2*low),upper)):
        if share <= 0:
            continue
        h,w = x.shape
        nodes = np.zeros(((h+stride-1)//stride+1,(w+stride-1)//stride+1))
        grid = (center[:,None]+np.array(direction)[:,None]*t-.5)/stride
        low_node = np.floor(grid).astype(int)
        for i,j in ((0,0),(0,1),(1,0),(1,1)):
            ix, iy = low_node[0]+i, low_node[1]+j
            valid = (ix>=0)&(ix<nodes.shape[1])&(iy>=0)&(iy<nodes.shape[0])
            weights = (1-np.abs(ix-grid[0]))*(1-np.abs(iy-grid[1]))
            np.add.at(nodes,(iy[valid],ix[valid]),(mass*weights)[valid]*share/stride**2)
        gx, gy = x/stride, y/stride
        base = bilinear(nodes,gx,gy)
        value = base.copy()
        for axis, coord in enumerate((gx,gy)):
            sx, sy = (1,0) if axis == 0 else (0,1)
            interior = (coord >= 1) & (coord <= nodes.shape[1-axis]-2)
            f = coord%1
            diff = bilinear(nodes,gx-sx,gy-sy)+bilinear(nodes,gx+sx,gy+sy)-2*base
            value -= interior*.5*f*(1-f)*diff
        image += np.maximum(0.,value)
    return image


def scene(count, shift):
    y,x = np.indices((128,192))
    layers = np.zeros((*x.shape,3))
    for channel, (center,a,b,angle) in enumerate(ELLIPSES):
        # Receivers are separate; the third ellipse's center stays behind the left film boundary.
        values = footprint(x,y,np.array(center)+shift,(np.cos(angle),np.sin(angle)),a,b,count)
        layers[...,channel] = np.where((x>=138)&(x<143),0.,values)
    return layers


def study():
    reference = scene(0,0.)
    moved = scene(0,.4)
    results = {}
    for count in (4,8):
        estimated, next_frame = scene(count,0.), scene(count,.4)
        residual = next_frame-estimated-(moved-reference)
        results[str(count)] = {
            'linearRgbRelativeL2':float(np.linalg.norm(estimated-reference)/np.linalg.norm(reference)),
            'unoccludedCrossingCenterRGB':estimated[64,96].tolist(),
            'relativeErrorInSubpixelMotionResponse':float(np.linalg.norm(residual)/np.linalg.norm(reference)),
            'offscreenBeamVisibleMassRatio':float(estimated[...,2].sum()/reference[...,2].sum()),
            'occluderMax':float(estimated[:,138:143].max()),
        }
    return {'size':[192,128],'referenceCrossingCenterRGB':reference[64,96].tolist(),'candidates':results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    save_json(args.output,study())
