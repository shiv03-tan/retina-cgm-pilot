"""Writes a small FAKE dataset in the AI-READI layout, to test the code. Results from it mean nothing."""
import numpy as np, pandas as pd, json, io, sys
from pathlib import Path
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGBaseline8Bit, generate_uid
from PIL import Image
rng=np.random.default_rng(0); R=Path(sys.argv[1]); n=60
G=["healthy","pre_diabetes_lifestyle_controlled","oral_medication_and_or_non_insulin_injectable_medication_controlled","insulin_dependent"]
ids=[str(1001+i) for i in range(n)]
g=[G[2+(i%2)] if i<56 else G[i%2] for i in range(n)]
(R/'clinical_data').mkdir(parents=True,exist_ok=True)
pd.DataFrame(dict(person_id=ids,age=rng.integers(40,80,n),study_group=g,clinical_site=[["UW","UAB","UCSD"][i%3] for i in range(n)],recommended_split="train")).to_csv(R/'participants.tsv',sep='\t',index=False)
names=["HbA1c (%)","BMI","Waist to Hip Ratio (WHR)","Systolic (mmHg)","Diastolic (mmHg)","Heart Rate (bpm)","Total Cholesterol (mg/dL)","Triglycerides (mg/dL)","HDL Cholesterol (mg/dL)","LDL Cholesterol (mg/dL)","Creatinine (mg/dL)","Urine Albumin (mg/dL)","Urine Creatinine (mg/dL)","Glucose (mg/dL)","C-Peptide (ng/mL)","INSULIN (ng/mL)","BUN/Creatinine ratio"]
pd.DataFrame([dict(person_id=i,measurement_source_value=m,value_as_number=rng.normal(7,1)) for i in ids for m in names]).to_csv(R/'clinical_data/measurement.csv',index=False)
W=R/'wearable_blood_glucose'; rows=[]
for i in ids:
    d=W/'continuous_glucose_monitoring/dexcom_g6'/i; d.mkdir(parents=True,exist_ok=True)
    T=pd.date_range('2024-01-01',periods=288*9,freq='5min',tz='UTC'); v=rng.normal(rng.normal(160,20),40,len(T)).round()
    c=[dict(effective_time_frame=dict(time_interval=dict(start_date_time=a.strftime('%Y-%m-%dT%H:%M:%SZ'))),blood_glucose=dict(unit='mg/dL',value="Low" if b<40 else float(b))) for a,b in zip(T,v)]
    (d/f'{i}_DEX.json').write_text(json.dumps(dict(header={},body=dict(cgm=c)))); rows.append(dict(person_id=i,glucose_filepath=f'/wearable_blood_glucose/continuous_glucose_monitoring/dexcom_g6/{i}/{i}_DEX.json'))
(d/f'{i}_DEX.json').write_text('{}')
pd.DataFrame(rows).to_csv(W/'manifest.tsv',sep='\t',index=False)
P=R/'retinal_photography'; rows=[]
for i in ids:
  for e in 'LR':
    for reg in ['Macula','Nasal','Temporal Periphery','Mosaic']:
      a=np.zeros((120,160,3),np.uint8); a[10:110,20:140]=[200,80,30]; a[10:110,20:140]=np.clip(a[10:110,20:140]+rng.normal(0,25,(100,120,3)),0,255)
      b=io.BytesIO(); Image.fromarray(a).save(b,'JPEG',quality=95,subsampling=1)
      ds=Dataset(); ds.file_meta=FileMetaDataset(); ds.file_meta.TransferSyntaxUID=JPEGBaseline8Bit; ds.file_meta.MediaStorageSOPClassUID='1.2.840.10008.5.1.4.1.1.77.1.5.1'; ds.file_meta.MediaStorageSOPInstanceUID=generate_uid()
      ds.SOPClassUID=ds.file_meta.MediaStorageSOPClassUID; ds.SOPInstanceUID=ds.file_meta.MediaStorageSOPInstanceUID
      ds.Rows,ds.Columns=120,160; ds.SamplesPerPixel=3; ds.PlanarConfiguration=0; ds.PhotometricInterpretation='YBR_FULL_422'; ds.BitsAllocated=ds.BitsStored=8; ds.HighBit=7; ds.PixelRepresentation=0; ds.NumberOfFrames=1
      ds.PixelData=encapsulate([b.getvalue()]); ds['PixelData'].VR='OB'
      f=P/'cfp/icare_eidon'/i/f'{i}_{e}_{reg[:3]}.dcm'; f.parent.mkdir(parents=True,exist_ok=True); ds.save_as(f,enforce_file_format=True)
      rows.append(dict(person_id=i,manufacturers_model_name='Eidon',laterality=e,anatomic_region=reg,imaging='Color Photography',filepath='/'+str(f.relative_to(R))))
f.write_bytes(b'broken')
# also break a used file
bad=P/'cfp/icare_eidon'/ids[0]; next(bad.glob('*_L_Nas*')).write_bytes(b'x')
pd.DataFrame(rows).to_csv(P/'manifest.tsv',sep='\t',index=False)
