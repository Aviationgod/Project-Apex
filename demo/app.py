"""Run from the project root: python -m streamlit run demo/app.py"""
import sys
sys.dont_write_bytecode=True
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from inference import (ROOT,bundled,load_models,predict,resample,validate,normal,
                       polyline_distance,training_length_range,range_warnings,length)
st.set_page_config(page_title='Project Apex — v1',layout='wide')
st.title('Project Apex — racing-line predictor')
st.write('v1 · augmented K=4 model · five-seed ensemble · inference only')
st.caption('This is a learned surrogate for a minimum-curvature optimizer, with no vehicle model. It does not simulate speed, grip or vehicle dynamics.')
models_cached=st.cache_resource(load_models)
lengths_cached=st.cache_data(training_length_range)
choice=st.radio('Track source',['Bundled held-out test track','Upload CSV'])
frame=None
optimal=None
if choice=='Bundled held-out test track':
    name=st.selectbox('Held-out test track',['Austin','Monza','Silverstone'])
    st.info('These tracks were held out from training. They are examples for evaluation, not for selecting settings.')
    frame=bundled(name)
    race=pd.read_csv(ROOT/f'racelines/{name}.csv')
    race.columns=[c.strip().lstrip('#').strip() for c in race.columns]
    optimal=race[['x_m','y_m']].to_numpy()
else:
    st.write('CSV columns: x_m, y_m, w_tr_right_m, w_tr_left_m. Supply at least 100 ordered points around a closed loop, in driving order, with widths in metres. Do not repeat the first point at the end.')
    st.caption('The closing segment joins the last point to the first. Uploaded coordinates and widths are periodically resampled to approximately 5 m spacing.')
    upload=st.file_uploader('Upload a track CSV',type=['csv'])
    if upload:
        try:
            original=validate(pd.read_csv(upload))
            for message in range_warnings(original,lengths_cached()): st.warning(message)
            frame=resample(original)
        except (ValueError,TypeError,pd.errors.ParserError) as exc:
            st.error(str(exc)); st.stop()
if frame is not None:
    for message in range_warnings(frame,lengths_cached()): st.warning(message)
    st.caption(f'{len(frame):,} points · lap length {length(frame):,.0f} m')
    if st.button('Predict racing line',type='primary'):
        try:
            with st.spinner('Running the five-seed ensemble on CPU…'):
                fractions,offsets,line=predict(frame,models_cached())
        except Exception as exc:
            st.error(f'Inference failed: {exc}'); st.stop()
        if optimal is not None:
            st.metric('Offset MAE vs optimal labels',f'{np.abs(offsets-frame.signed_offset_m.to_numpy()).mean():.3f} m')
            st.metric('Mean geometric distance to optimal polyline',f'{polyline_distance(line,optimal).mean():.3f} m')
            st.caption('Offset MAE uses the original nearest-sample labels; geometric distance measures the plotted path against segments of the native optimal line. No evaluation smoothing is applied.')
        center=frame[['x_m','y_m']].to_numpy()
        normals=normal(center)
        fig,ax=plt.subplots(figsize=(10,7))
        def draw(xy,**kwargs):
            closed=np.vstack([xy,xy[0]])
            ax.plot(closed[:,0],closed[:,1],**kwargs)
        draw(center+normals*frame.w_tr_left_m.to_numpy()[:,None],color='black',lw=.8,label='Track boundaries')
        draw(center-normals*frame.w_tr_right_m.to_numpy()[:,None],color='black',lw=.8)
        draw(center,color='gray',ls='--',lw=.8,label='Centerline')
        if optimal is not None: draw(optimal,color='green',lw=1.3,label='Optimal line')
        draw(line,color='royalblue',lw=1.5,label='Predicted line')
        ax.set_aspect('equal'); ax.set(xlabel='X (m)',ylabel='Y (m)')
        ax.legend(); ax.grid(alpha=.2)
        st.pyplot(fig); plt.close(fig)
        st.write('The blue line is the ensemble prediction, positioned left or right of the dashed centerline. Black lines show the supplied track boundaries; green shows the reference optimizer line when available.')
        st.caption('Bounded offsets keep sampled predictions within the supplied per-side widths. They do not certify a physically feasible or polygon-contained continuous driving path.')
