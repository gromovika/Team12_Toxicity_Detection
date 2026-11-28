import numpy as np
from nlp_extension.experiment import flags, select_weight, review_policy, predict
from nlp_extension.telegram_prepare import flatten, mask

def test_flags_and_mask():
    assert flags('Привет!!!')['repeated_punctuation']
    assert flags('не надо')['negation']
    assert '[USER]' in mask('Привет @sample')
    assert flatten(['Привет ',{'type':'bold','text':'мир'}])=='Привет мир'

def test_positive_weights():
    y=np.array(['neutral','offensive','toxic'])
    p=np.eye(3)
    b,grid=select_weight(y,[p,p]); assert len(grid)==19
    assert b['nb_weight']==.5 and b['lr_weight']==.5
    assert np.array_equal(predict(p),y)

def test_review_policy():
    y=np.array(['neutral','offensive','toxic']); p=np.eye(3)
    r=review_policy(y,p,y,p)
    assert r['selected']['coverage']==1 and r['test']['accepted_accuracy']==1
