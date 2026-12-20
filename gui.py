"""PCB Inspector — place this file in the repository root; run streamlit run gui.py."""
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
st.set_page_config(page_title='PCB Inspector', page_icon='🔬', layout='wide')
try:
    from src.surf_registration import register_pair
    from src.morphological_detector import (MorphConfig, MorphOp, MorphologicalDetector,
                                        TopologyClassifier, transform_boxes, CLASS_NAMES)
    import src.train_cnn as tc
    import src.integrate_cnn as hybrid
except ImportError as exc:
    st.error(f'Cannot import project modules: {exc}. Place gui.py in the repository root and install requirements.')
    st.stop()

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mean, std, size = tc.load_normalization(tc.DEFAULT_NORMALIZATION)
    mapping, reverse = tc.load_class_mapping(tc.DEFAULT_CLASS_MAPPING)
    reverse = {int(k): v for k, v in reverse.items()}
    order = [reverse[i] for i in range(len(mapping))]
    model, checkpoint = tc.load_model_from_checkpoint(hybrid.DEFAULT_CHECKPOINT, device)

    model.eval()
    return model, device, tc.build_transform(mean, std, augment=False), size, order


def decode(file):
    with Image.open(io.BytesIO(file.getvalue())) as im:
        if min(im.size) < 16 or max(im.size) > 6000:
            raise ValueError('Image dimensions must be between 16 and 6000 pixels.')
        return np.array(im.convert('RGB'))


def inspect_board(template, test, threshold, diff_threshold, tta, copper_dark, progress):
    started = time.perf_counter()
    progress(10, 'Registering images with SURF…')
    reg = register_pair(template, test)
    if not reg['valid_mask'].any():
        raise ValueError('Registration produced no valid overlap.')
    progress(30, 'Finding candidate regions…')
    config = MorphConfig(alignment='surf', threshold_method='binary', binary_threshold=diff_threshold,
        min_area=40, max_area=8000, min_aspect_ratio=.15, max_aspect_ratio=6.,
        valid_erode=3, diff_tolerance=2, min_score=.25, min_thickness=1.5,
        morph_method='default', morph_ops=tuple(MorphOp(op, kernel_size=k, shape='ellipse')
        for op,k in [('open',3),('close',5),('dilate',3)]))
    aligned = reg['aligned_gray']
    detection = MorphologicalDetector(config).detect(reg['reference_gray'], aligned, valid_mask=reg['valid_mask'])
    boxes = TopologyClassifier(copper_dark=copper_dark).predict_boxes(detection.aligned_template, aligned, detection.boxes)
    h,w = test.shape[:2]
    boxes = transform_boxes(boxes, np.linalg.inv(reg['homography']), w, h)
    progress(50, 'Preparing candidate crops…')
    rows, crops = [], []
    for idx,b in enumerate(boxes, 1):
        cx,cy = (b.x1+b.x2)/2,(b.y1+b.y2)/2
        hw,hh = (b.x2-b.x1)*.8,(b.y2-b.y1)*.8
        x1,x2 = max(0,min(w-1,round(cx-hw))),max(0,min(w,round(cx+hw)))
        y1,y2 = max(0,min(h-1,round(cy-hh))),max(0,min(h,round(cy+hh)))
        if x2<=x1 or y2<=y1: continue
        px,py = max(3,int((x2-x1)*.2)),max(3,int((y2-y1)*.2))
        crop = test[max(0,y1-py):min(h,y2+py+1),max(0,x1-px):min(w,x2+px+1)]
        # Match the repository's JPEG candidate export before preprocessing.
        ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(crop,cv2.COLOR_RGB2BGR))
        if not ok: raise RuntimeError('Candidate encoding failed')
        with Image.open(io.BytesIO(encoded.tobytes())) as im:
            crops.append(im.convert('RGB'))
        rows.append(dict(image_id='upload',defect_idx=idx,class_id=int(b.class_id),
            class_name=CLASS_NAMES[b.class_id],score=round(float(b.score),4),bbox_x1=x1,bbox_y1=y1,
            bbox_x2=x2,bbox_y2=y2,crop_path=f'candidate_{idx}',source_test_path='uploaded_image',_order=len(rows)))
    records=[]
    device_name='Not needed (no candidates)'
    if rows:
        progress(65, 'Running trained CNN…')
        model,device,preprocess,size,order=load_model()
        device_name=str(device)
        probabilities=[]
        k=hybrid.TTA_VARIANTS[tta]
        with torch.inference_mode():
            for start in range(0,len(crops),16):
                batch=[]
                for crop in crops[start:start+16]:
                    image=tc.resize_with_padding(crop,size=size)
                    batch.append(torch.stack([preprocess(hybrid.dihedral_image(image,i)) for i in range(k)]))
                tensor=torch.stack(batch).to(device)
                n=tensor.shape[0]
                logits=model(tensor.flatten(0,1))
                probabilities.append(logits.softmax(dim=1).reshape(n,k,-1).mean(dim=1).cpu().numpy())
        progress(85, 'Applying hybrid fusion rules…')
        fusion=json.loads((ROOT/'configs/hybrid_fusion_val.json').read_text(encoding='utf-8'))
        records=hybrid.build_records(pd.DataFrame(rows),np.concatenate(probabilities),order,threshold,fusion)
    progress(100,'Inspection complete')
    return dict(reg=reg,detection=detection,records=records,crops=crops,test=test,
                elapsed=time.perf_counter()-started,device=device_name)


COLORS={'open':(255,85,85),'short':(255,190,45),'copper':(60,180,255),
        'mousebite':(220,100,255),'pin-hole':(70,230,170),'spur':(255,130,50)}

def annotate(image, records):
    canvas=image.copy()
    for r in records:
        color=COLORS.get(r['final_class'],(180,180,180)) if r['accepted'] else (150,150,150)
        x1,y1,x2,y2=[r['bbox_'+k] for k in ('x1','y1','x2','y2')]
        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
        label=f"#{r['defect_idx']} {r['final_class'] if r['accepted'] else r['status']}"
        cv2.putText(canvas,label,(x1,max(12,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    return canvas

st.title('PCB Inspector')
st.caption('#### SURF registration · Morphological detection · CNN classification · Hybrid fusion')

with st.sidebar:
    st.header('Inspection settings')
    threshold=st.slider('CNN confidence threshold',0.,1.,.35,.01)
    diff_threshold=st.slider('Difference threshold',0,255,40)
    tta=st.selectbox('Test-time augmentation',['d8','d4','none'])
    copper_dark=st.checkbox('Copper is dark',value=True)
    st.caption('Defaults follow the repository validation configuration. Changes may affect performance.')
    st.info('Upload matching reference and test scans of the same PCB design.')

col1,col2 = st.columns(2)
with col1:
    template_file = st.file_uploader('01 / Reference (defect-free)',type=['png','jpg','jpeg','bmp'], key='reference')
with col2:
    test_file = st.file_uploader('02 / Test board',type=['png','jpg','jpeg','bmp'], key='test')

if not template_file or not test_file:
    st.session_state.pop('inspection',None)
    st.info('Upload both images to begin.')
    st.stop()

try:
    template,test=decode(template_file),decode(test_file)
except Exception as exc:
    st.error(str(exc)); st.stop()


col1.image(template,caption='Reference PCB'); col2.image(test,caption='Test PCB')
key=(hashlib.sha256(template_file.getvalue()).hexdigest(),hashlib.sha256(test_file.getvalue()).hexdigest(),threshold,diff_threshold,tta,copper_dark)

if st.session_state.get('inspection_key')!=key:
    st.session_state.pop('inspection',None)
if st.button('Run defect detection',type='primary',use_container_width=True):
    st.session_state.pop('inspection',None)
    bar=st.progress(0,text='Starting inspection…')
    try:
        st.session_state['inspection']=inspect_board(template,test,threshold,diff_threshold,tta,copper_dark,lambda n,t:bar.progress(n,text=t))
        st.session_state['inspection_key']=key
    except Exception as exc:
        st.error(f'Inspection failed: {exc}')
        with st.expander('Technical details'): st.exception(exc)
    finally: bar.empty()

if 'inspection' not in st.session_state: st.stop()

r=st.session_state['inspection']; records=r['records']; accepted=[x for x in records if x['accepted']]
low=sum(x['status']=='low_confidence' for x in records)

cols=st.columns(4)
for col,label,value in zip(cols,['Detected defects','Candidates','Low confidence','Processing time'],[len(accepted),len(records),low,f"{r['elapsed']:.2f} s"]): col.metric(label,value)
if accepted: st.warning('Defects detected. Review the highlighted regions.')
elif low: st.warning('No accepted defects; uncertain candidates require review.')
else: st.success('No defects detected by this inspection (not a guarantee of a defect-free board).')
st.caption(f"Inference device: {r['device']} | CNN confidence refers to the original CNN prediction, not calibrated fused confidence.")
summary,stages,details=st.tabs(['Inspection result','Processing stages','Candidate details'])
with summary:
    show_all=st.checkbox('Show rejected and uncertain candidates')
    marked=annotate(test,records if show_all else accepted)
    st.image(marked,caption='Results in original test-image coordinates',use_container_width=True)
    if accepted:
        st.bar_chart(pd.Series([x['final_class'] for x in accepted]).value_counts().rename('Count'))
    buf=io.BytesIO(); Image.fromarray(marked).save(buf,format='PNG')
    st.download_button('Download annotated image',buf.getvalue(),'inspection.png','image/png')
    st.download_button('Download inspection JSON',json.dumps({'settings':{'threshold':threshold,'difference_threshold':diff_threshold,'tta':tta,'copper_dark':copper_dark},'candidates':records,'final_detections':accepted},indent=2),'inspection.json','application/json')
with stages:
    a,b=st.columns(2)
    a.image(r['reg']['aligned_image'],caption='SURF aligned test')
    b.image(r['reg']['valid_mask'].astype(np.uint8)*255,caption='Validity mask')
    a.image(r['detection'].diff,caption='Difference image',clamp=True)
    b.image(r['detection'].mask.astype(np.uint8)*255 if r['detection'].mask.max()<=1 else r['detection'].mask,caption='Morphological mask')
    st.json(r['reg']['metrics'])
with details:
    if not records: st.info('No candidate regions found.')
    else:
        df=pd.DataFrame(records)
        fields=['defect_idx','morph_class','cnn_predicted_class','cnn_confidence','fused_class','status','fusion_rule']
        st.dataframe(df[fields],use_container_width=True,hide_index=True)
        st.download_button('Download candidate CSV',df.to_csv(index=False).encode(),'candidates.csv','text/csv')
        idx=st.selectbox('Inspect candidate',range(len(records)),format_func=lambda i:f"#{records[i]['defect_idx']} — {records[i]['fused_class']}")
        a,b=st.columns(2)
        a.image(r['crops'][idx],caption='CNN input crop',width=240)
        probs={k[5:]:v for k,v in records[idx].items() if k.startswith('prob_')}
        b.bar_chart(pd.Series(probs,name='Probability'))
        st.json(records[idx])
