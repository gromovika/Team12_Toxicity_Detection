import numpy as np
from nlp_extension.study import LABELS, choose, score
def test_perfect_ovr():
    result = score(LABELS,np.eye(3))
    assert result['macro_ap_ovr']==1 and result['weighted_f1']==1
    assert result['confusion_matrix']==np.eye(3).tolist()
def test_rank_by_validation():
    results = {'a':dict(macro_f1=.8,toxic_recall=.8,accuracy=.91),
               'b':dict(macro_f1=.8,toxic_recall=.9,accuracy=.90)}
    assert choose(results)=='b'
