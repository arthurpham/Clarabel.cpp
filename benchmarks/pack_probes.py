from pathlib import Path
import json
import maros
import native32

out=Path('bin')
for name in ['QRECIPE','QSC205','QPCBLEND','CVXQP1_S','PRIMAL1','DUAL1']:
    p,q,a,b,e = maros.load(Path('maros-data/data')/(name+'.mat'))
    (out/(name+'.txt')).write_text(maros.encode(p,q,a,b,e))
    cones=[{"ZeroConeT":e},{"NonnegativeConeT":len(b)-e}]
    problem = [native32.csc(p),q.tolist(),native32.csc(a),b.tolist(),cones]
    (out/(name+'.json')).write_text(json.dumps(problem,allow_nan=False))
