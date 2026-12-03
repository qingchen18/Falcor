"""Best single-direction, disjoint, inscribed rectangle cover for one optical footprint.

This is an optimistic offline bound on the flux retained by a constant number of
screen-aligned rectangle updates. All samples inside a rectangle use the exact kernel.
"""

import numpy as np


def optimal_strip_flux(kernel, max_rectangles):
    y, x = np.nonzero(kernel > 0)
    kernel = kernel[y.min():y.max()+1, x.min():x.max()+1]
    positive = kernel > 0
    height, width = kernel.shape
    left = np.where(positive.any(axis=1), np.argmax(positive,axis=1), width)
    right = np.where(positive.any(axis=1), width-np.argmax(positive[:,::-1],axis=1), 0)
    integral = np.pad(kernel.cumsum(axis=0).cumsum(axis=1), ((1,0),(1,0)))
    # For rows [start, end) the best included rectangle spans their common positive columns.
    flux = np.zeros((height+1,height+1))
    for start in range(height):
        lo = np.maximum.accumulate(left[start:])
        hi = np.minimum.accumulate(right[start:])
        end = np.arange(start+1,height+1)
        mass = integral[end,hi]-integral[start,hi]-integral[end,lo]+integral[start,lo]
        flux[start,end] = np.where(hi>lo,mass,0.)
    # Skipping any row is allowed, as are fewer than the budgeted number of rectangles.
    best = np.zeros(height+1)
    retained = []
    for _ in range(max_rectangles):
        updated = np.zeros_like(best)
        for end in range(1,height+1):
            updated[end] = max(updated[end-1], np.max(best[:end]+flux[:end,end]))
        best = updated
        retained.append(best[-1]/kernel.sum())
    return np.asarray(retained)


def study():
    y,x = np.mgrid[-64:65,-88:89]
    cases = dict(round=(25.,25.,0.), flat=(55.,2.,0.), diagonal=(55.,2.,45.), oblique=(55.,2.,17.))
    shifts = ((.15,.27),(.25,-.41),(-.22,.05),(-.32,-.19))
    counts = (1,2,4,8,16)
    result = dict(rectangles=list(counts),subpixelShifts=shifts,cases={})
    for name,(major,minor,degrees) in cases.items():
        theta = np.deg2rad(degrees)
        a,b = np.cos(theta),np.sin(theta)
        ratios = []
        for sx,sy in shifts:
            u = ((x-sx)*a+(y-sy)*b)/major
            v = (-(x-sx)*b+(y-sy)*a)/minor
            kernel = np.maximum(0.,1.-u*u-v*v)
            best = np.maximum(optimal_strip_flux(kernel,max(counts)),optimal_strip_flux(kernel.T,max(counts)))
            if np.min(np.diff(best)) < -1e-10 or max(best)>1.+1e-10:
                raise ValueError('Invalid optimal flux')
            ratios.append(np.minimum(1.,best[np.asarray(counts)-1]))
        result['cases'][name] = dict(semiaxes=[major,minor],angleDegrees=degrees,
            bestRetainedFluxAcrossShifts=np.max(ratios,axis=0).tolist(),
            worstRetainedFluxAcrossShifts=np.min(ratios,axis=0).tolist())
    return result


if __name__=='__main__':
    import json

    print(json.dumps(study(),indent=2,allow_nan=False))
