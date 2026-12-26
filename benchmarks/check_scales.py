"""Preserve solutions and change units for variables and whole cone blocks."""
import verify_dense as v
import numpy as np
generate = v.sample
def sample(family,i,active):
    label,cones,p,q,a,b,target=generate(family,i+17841,active)
    rng=np.random.default_rng(11663+i)
    r=1+(i//7)%3
    d=10.**rng.uniform(-r,r,len(q))
    e=np.repeat(10.**rng.uniform(-r,r,len(cones)),3)
    return (label,cones,d[:,None]*p*d,q*d,e[:,None]*a*d,e*b,target)
v.sample=sample
v.run()
