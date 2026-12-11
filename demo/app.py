"""Run from the project root: python -m streamlit run demo/app.py"""
import sys
sys.dont_write_bytecode=True
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from inference import (ROOT,bundled,load_models,predict,resample,validate,normal,
                       polyline_distance,training_length_range,range_warnings,length)
from tools.extract_track import extract_track


def clear_results():
    st.session_state.pop('raceline_result', None)


def needs_direction_reverse(pts, direction):
    if direction not in ('Clockwise', 'Anticlockwise'):
        raise ValueError('Choose Clockwise or Anticlockwise.')
    # Center first to avoid cancellation from a large image-coordinate origin.
    centered = pts - pts.mean(axis=0)
    following = np.roll(centered, -1, axis=0)
    area_twice = np.sum(centered[:, 0] * following[:, 1]
                        - following[:, 0] * centered[:, 1])
    if not np.isfinite(area_twice) or area_twice == 0:
        raise ValueError('The traced loop has no clear signed area; driving direction cannot be determined.')
    # Positive shoelace area is CLOCKWISE when image y increases downward.
    return bool((area_twice > 0) != (direction == 'Clockwise'))


@st.cache_data(show_spinner=False)
def image_track(data, lap_km, width_m, direction):
    gray = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    frame, pts, report, warnings = extract_track(gray, lap_km * 1000, width_m, reverse=False)
    if needs_direction_reverse(pts, direction):
        pts = pts[::-1].copy()
        frame = frame.iloc[::-1].reset_index(drop=True)
        # Reversing swaps left/right; image extraction currently gives equal widths.
        frame[['w_tr_left_m', 'w_tr_right_m']] = frame[['w_tr_right_m', 'w_tr_left_m']].to_numpy()
    # Already sampled at ~5 m by the extractor; do not resample a second time.
    return gray, pts, validate(frame), report, warnings


st.set_page_config(page_title='Project Apex — v1',layout='wide')
st.title('Project Apex — racing-line predictor')
st.write('v1 · augmented K=4 model · five-seed ensemble · inference only')
st.caption('This is a learned surrogate for a minimum-curvature optimizer, with no vehicle model. It does not simulate speed, grip or vehicle dynamics.')
models_cached=st.cache_resource(load_models)
lengths_cached=st.cache_data(training_length_range)
choice=st.radio('Track source',['Bundled held-out test track','Upload CSV','Upload image'],on_change=clear_results)
frame=None
optimal=None
if choice=='Bundled held-out test track':
    name=st.selectbox('Held-out test track',['Austin','Monza','Silverstone'],on_change=clear_results)
    st.info('These tracks were held out from training. They are examples for evaluation, not for selecting settings.')
    frame=bundled(name)
    race=pd.read_csv(ROOT/f'racelines/{name}.csv')
    race.columns=[c.strip().lstrip('#').strip() for c in race.columns]
    optimal=race[['x_m','y_m']].to_numpy()
elif choice=='Upload CSV':
    st.write('CSV columns: x_m, y_m, w_tr_right_m, w_tr_left_m. Supply at least 100 ordered points around a closed loop, in driving order, with widths in metres. Do not repeat the first point at the end.')
    st.caption('The closing segment joins the last point to the first. Uploaded coordinates and widths are periodically resampled to approximately 5 m spacing.')
    upload=st.file_uploader('Upload a track CSV',type=['csv'],on_change=clear_results)
    if upload:
        try:
            original=validate(pd.read_csv(upload))
            frame=resample(original)
        except (ValueError,TypeError,pd.errors.ParserError) as exc:
            st.error(str(exc)); st.stop()
else:
    st.write('Upload one dark closed track line on a light background (PNG or JPEG).')
    st.caption('Image scale and constant widths are assumptions, not measurements. Extraction settings are fixed.')
    upload=st.file_uploader('Upload track image',type=['png','jpg','jpeg'],on_change=clear_results)
    lap_km=st.number_input('Lap length (km)',min_value=0.5,value=4.5,step=0.1,on_change=clear_results)
    width_m=st.number_input('Width per side (m)',min_value=0.1,value=7.0,step=0.1,on_change=clear_results)
    direction=st.radio('Driving direction',['Clockwise','Anticlockwise'],index=0,
                       help='As seen in the uploaded image.',on_change=clear_results)
    if upload:
        try:
            gray,pts,frame,report,warnings=image_track(upload.getvalue(),lap_km,width_m,direction)
        except Exception as exc:
            clear_results()
            st.error(f'Image extraction failed: {exc}'); st.stop()
        for warning in warnings: st.warning(warning)
        fig,ax=plt.subplots(figsize=(9,5))
        ax.imshow(gray,cmap='gray')
        pixels=frame[['x_m','y_m']].to_numpy()/report['metres_per_pixel']
        pixels[:,1]*=-1
        pixels=np.vstack([pixels,pixels[0]])
        ax.plot(pixels[:,0],pixels[:,1],color='red',lw=1)
        ax.set_title('Final model centerline over uploaded image')
        ax.axis('off')
        st.pyplot(fig); plt.close(fig)
        st.caption(f"Ordered {report['ordered_pixels']} of {report['skeleton_pixels']} skeleton pixels. Red is the exact centerline used for the CSV and model.")
        st.metric('Mean centerline-to-skeleton distance',f"{report['mean_skeleton_distance_m']:.3f} m")
        st.metric('Max sampled centerline-to-skeleton distance',f"{report['max_skeleton_distance_m']:.3f} m")
        st.caption('Distances use samples at most 0.5 image pixels apart along the final closed line, measured to the nearest skeleton pixel centre and converted using the assumed lap length. Pixel quantisation contributes to these distances; this is not a continuous-distance guarantee.')
        st.download_button('Download track CSV',frame.to_csv(index=False).encode('utf-8'),
                           file_name='extracted_track.csv',mime='text/csv')
if frame is not None:
    for message in range_warnings(frame,lengths_cached()): st.warning(message)
    st.caption(f'{len(frame):,} points · lap length {length(frame):,.0f} m')
    if st.button('Generate raceline',type='primary'):
        clear_results()
        try:
            with st.spinner('Running the five-seed ensemble on CPU…'):
                st.session_state.raceline_result=predict(frame,models_cached())
        except Exception as exc:
            st.error(f'Inference failed: {exc}'); st.stop()
    if 'raceline_result' in st.session_state:
        fractions,offsets,line=st.session_state.raceline_result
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
