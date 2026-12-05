from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path(__file__).resolve().parent
d=json.loads((out/'analysis.json').read_text(encoding='utf-8'))
native=d['native'];pairs=d['pairs'];cases=d['cases']
datasets=['common_qwen_fp8_e4m3fn','common_qwen_fp8_e5m2','common_deepseek_fp8_e4m3fn','common_deepseek_fp8_e5m2']
labels=['Qwen E4M3FN','Qwen E5M2','DeepSeek E4M3FN','DeepSeek E5M2']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f6f7f8','axes.facecolor':'white','text.color':'#1c2d3a','axes.labelcolor':'#1c2d3a','svg.fonttype':'none'})
colors=['#7095af','#23486b','#b65d34','#73a397','#d2a352']
def finish(fig,name,title,subtitle,note):
 fig.suptitle(title,x=.07,y=.98,ha='left',fontsize=18,fontweight='bold');fig.text(.07,.90,subtitle,fontsize=10);fig.text(.07,.025,note,fontsize=9,color='#4e606e');fig.tight_layout(rect=[.03,.08,.99,.85]);fig.savefig(out/(name+'.svg'));fig.savefig(out/(name+'.png'),dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(12,6));pos=np.arange(4)
for i,c in enumerate(['zstd:1','zstd:3','zstd:9','lz4','snappy']):
 vals=[100*(1-1/next(n['compression_ratio'] for n in native if n['dataset']==ds and n['codec']==c)) for ds in datasets];ax.bar(pos+(i-2)*.15,vals,.14,color=colors[i],label=c)
ax.axhline(0,color='#52616d',lw=1);ax.set_xticks(pos,labels);ax.set_ylabel('Storage saved (%)');ax.set_ylim(-3,33);ax.legend(ncol=5,frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
finish(fig,'scaled_fp8_savings','How much space does scaled FP8 actually save?','Native CPU-GPU codecs · quantized data and FP32 scales included','Saved = 1 − 1/ratio. Negative values mean expansion. Source: 4 December 2026 snapshot.')
fig,axes=plt.subplots(2,2,figsize=(12,8.5))
for ax,ds,label in zip(axes.flat,datasets,labels):
 ps=[p for p in pairs if p['dataset']==ds];ax.scatter([p['balanced_relative'] for p in ps],[p['saved_pp'] for p in ps],s=35,c=['#26856a' if p['saved_pp']>0 and p['balanced_relative']>1 else '#23486b' for p in ps],alpha=.75)
 ax.axvline(1,color='#b65d34',ls='--',lw=1);ax.axhline(0,color='#52616d',lw=1);ax.set_xscale('log');ax.set_xlim(.05,1.6);ax.set_ylim(-10,19);ax.set_title(label,loc='left');ax.set_xlabel('Balanced codec-rate proxy / native');ax.set_ylabel('Additional savings (percentage points)');ax.grid(alpha=.15)
finish(fig,'scaled_fp8_tradeoff','Does preprocessing improve space and speed together?',f'{len(pairs)} same-codec full-input pairs · upper-right of dashed line improves both recorded metrics','Proxy = 2/(1/encode + 1/decode). Cross-run timing is observational; this is not serving throughput.')
fig,axes=plt.subplots(1,2,figsize=(12,6));width=.32
for i,(key,title) in enumerate([('enc_relative','CPU encode rate / native'),('dec_relative','GPU decode rate / native')]):
 ax=axes[i];vals=[c[key] for c in cases];bars=ax.bar(pos,vals,color='#b65d34');ax.set_yscale('log');ax.set_ylim(.003,2);ax.axhline(1,color='#23486b',ls='--');ax.set_xticks(pos,['Qwen\nE4M3FN','Qwen\nE5M2','DeepSeek\nE4M3FN','DeepSeek\nE5M2']);ax.set_title(title,loc='left');ax.bar_label(bars,fmt='%.3f×',padding=3,fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
finish(fig,'scaled_fp8_autoselection','The largest space gains carry substantial timing costs','Bitplanes + lc-tupl4-rre-clog-cpu-gpu · largest additional savings in each measured subset','Matched codec and source bytes; separate runs and transform timing scopes prevent a causal speedup claim.')
