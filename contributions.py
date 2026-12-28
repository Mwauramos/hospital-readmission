"""Binary logistic regression decomposition on the log-odds scale."""
import numpy as np
from sklearn.linear_model import LogisticRegression

def decompose(model, scaler, row):
    if not isinstance(model, LogisticRegression) or len(model.classes_) != 2 or not getattr(scaler, "with_mean", False):
        raise ValueError("Expected binary logistic regression and a centred training scaler")
    scaled = scaler.transform(row)
    reference = scaler.transform(np.asarray(scaler.mean_).reshape(1, -1))
    values = (scaled[0]-reference[0])*model.coef_[0]
    if not np.isclose(model.decision_function(reference)[0]+values.sum(),model.decision_function(scaled)[0]):
        raise ValueError("Explanation consistency check failed")
    return model.predict_proba(scaled)[0,1], values
