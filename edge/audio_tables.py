"""Export deterministic Librosa Slaney filters/DCT/window for the 16k live protocol."""
import argparse
from pathlib import Path
import librosa
import numpy as np
from scipy.fft import dct

def generate(destination: Path):
 filters=librosa.filters.mel(sr=22050,n_fft=2048,n_mels=128,dtype=np.float32)
 starts=[];counts=[];offsets=[];weights=[]
 for row in filters:
  ids=np.flatnonzero(row);starts.append(int(ids[0]));counts.append(len(ids));offsets.append(len(weights));weights.extend(row[ids])
 arrays=[('uint16_t','edge_mel_start',starts),('uint16_t','edge_mel_count',counts),('uint16_t','edge_mel_offset',offsets),
         ('float','edge_mel_weights',weights),('float','edge_hann',np.hanning(2049)[:-1]),
         ('float','edge_fft_cos',np.cos(2*np.pi*np.arange(1024)/2048)),('float','edge_fft_sin',np.sin(2*np.pi*np.arange(1024)/2048)),
         ('float','edge_dct',dct(np.eye(128),type=2,axis=0,norm='ortho')[:10].reshape(-1))]
 lines=['/* Generated with edge.audio_tables: 22050Hz/2048FFT/128 Slaney mels/10 MFCC. */']
 for dtype,name,values in arrays:
  def literal(x):
   if dtype!='float':return str(int(x))
   s=format(float(np.float32(x)),'.9g')
   return s+('f' if '.' in s or 'e' in s else '.0f')
  lines.append('static const %s %s[%d] = {%s};'%(dtype,name,len(values),','.join(literal(x) for x in values)))
 destination.write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('destination',type=Path);generate(p.parse_args().destination)
