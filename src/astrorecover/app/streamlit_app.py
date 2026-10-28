"""Early Streamlit placeholder; core research logic belongs in the package modules."""
import streamlit as st

st.set_page_config(page_title="AstroRecover AI", layout="wide")
st.title("AstroRecover AI")
st.caption("Deep learning-based recovery of degraded scientific imagery")
st.warning(
    "This interface is a scaffold. The current runnable baseline is the synthetic chunk-loss "
    "demo; model inference, calibrated uncertainty and selective retransmission are not yet integrated."
)
st.markdown("""
### Current development stages

1. Deterministic application-level chunk-loss simulation.
2. Exact recovery baseline and payload accounting.
3. Trained restoration model and uncertainty evaluation.
4. Scientific-image validation and user interface integration.

Run the baseline from the repository root:

```bash
python scripts/run_mvp.py --loss-ratio 0.30 --tile-size 32 --seed 42
```
""")
