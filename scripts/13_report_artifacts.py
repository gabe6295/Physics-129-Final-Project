"""Generate publication assets from the frozen Physics 129 analysis."""
from pathlib import Path
from importlib import import_module
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2
import pyarrow.parquet as pq
import fitz

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'
REPORT=ROOT/'report'
FIG=REPORT/'figures'
TAB=REPORT/'tables'
DATA=REPORT/'data'
for folder in (FIG,TAB,DATA): folder.mkdir(parents=True,exist_ok=True)
BLUE='#0072B2'; ORANGE='#D55E00'; GREEN='#009E73'; GRAY='#555555'; PURPLE='#7953A0'
plt.rcParams.update({'font.size':9,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'lines.linewidth':1.5,'pdf.fonttype':42,'savefig.dpi':320,'figure.constrained_layout.use':True})

def rows(path):
    with (ROOT/path).open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))

def js(path): return json.loads((ROOT/path).read_text(encoding='utf-8'))
def array(rs,key): return np.array([float(r[key]) for r in rs])
def select(rs,**kwargs): return [r for r in rs if all(r[k]==v for k,v in kwargs.items())]
def save(fig,name):
    for ext in ('pdf','png'): fig.savefig(FIG/f'{name}.{ext}',facecolor='white')
    plt.close(fig)

def figure1():
    src=fitz.open(ROOT/'References/Documents/CERN-THESIS-2020-043.pdf')
    doc=fitz.open(); page=doc.new_page(width=504,height=535)
    # The four panels preserve the original vectors and particle labels.
    panels=[(35,(75,305,545,435),'(a) Top-associated Higgs production (ttH)'),(34,(95,522,530,649),'(b) Gluon fusion, vector-boson fusion and VH'),(36,(94,103,531,232),'(c) Single-top Higgs production (tHjb)'),(38,(85,546,528,676),'(d) Higgs decay to two photons')]
    for i,(p,box,label) in enumerate(panels):
        y=9+i*129
        page.insert_text((15,y+11),label,fontsize=10,fontname='hebo')
        page.show_pdf_page(fitz.Rect(14,y+16,490,y+125),src,p,clip=fitz.Rect(box))
    page.insert_text((15,528),'Source: J. E. Dickinson, CERN-THESIS-2020-043, Figs. 2.8, 2.6, 2.10 and 2.15.',fontsize=7,fontname='helv')
    dest=FIG/'figure_01_feynman_diagrams.pdf'; doc.save(dest,garbage=4,deflate=True)
    page.get_pixmap(matrix=fitz.Matrix(320/72,320/72),alpha=False).save(FIG/'figure_01_feynman_diagrams.png')
    doc.close(); src.close()

def figure2():
    source=rows('results/feature_analysis/feature_histograms.csv')
    features=[('n_jets',r'$N_{\mathrm{jets}}$'),('n_bjets',r'$N_{b\mathrm{-jets}}$'),('bjet1_pt',r'Leading $b$-jet $p_T$ [GeV]'),('best_mbjj',r'Reconstructed $m_{bjj}$ [GeV]'),('ht_jets',r'Jet $H_T$ [GeV]'),('sphericity','Sphericity')]
    features_data=pq.read_table(ROOT/'data/processed/features/features.parquet',columns=['sample_group','m_yy']+[f for f,_ in features]).to_pydict()
    mass=np.asarray(features_data['m_yy']); side=(np.asarray(features_data['sample_group'])=='data') & ((mass<120)|(mass>=130))
    assert side.sum()==935
    fig,axs=plt.subplots(2,3,figsize=(7.2,4.85))
    for ax,(feature,label) in zip(axs.flat,features):
        for sample,label_s,color,style in [('ttH',r'$t\bar tH$',BLUE,'-'),('other_higgs','Other Higgs',ORANGE,'--'),('collision','Tight sidebands',GRAY,':')]:
            rs=select(source,sample=sample,channel='inclusive',feature=feature)
            weights=array(rs,'sumw'); edges=np.r_[array(rs,'bin_low'),float(rs[-1]['bin_high'])]
            if sample=='collision':
                x=np.asarray(features_data[feature],dtype=float); weights=np.histogram(x[side & np.isfinite(x)],bins=edges)[0]
            ax.stairs(weights/weights.sum(),edges,label=label_s,color=color,linestyle=style)
        ax.set_xlabel(label); ax.set_ylabel('Fraction / bin'); ax.axhline(0,color='#bbb',lw=.5)
        if feature in ('n_jets','n_bjets'): ax.set_xticks(np.arange(1,9 if feature=='n_jets' else 5))
        limits={'n_jets':(.5,8.5),'n_bjets':(.5,4.5),'bjet1_pt':(0,350),'best_mbjj':(0,650),'ht_jets':(0,800)}
        if feature in limits: ax.set_xlim(limits[feature])
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False, fontsize=9)
    save(fig,'figure_02_feature_distributions')

def figure3():
    roc=rows('models/bdt_training/roc.csv'); metrics=rows('models/bdt_training/metrics.csv'); fig,axs=plt.subplots(1,2,figsize=(7.2,3.15))
    for model,label,col,style in [('A','A',GRAY,':'),('B','B',GREEN,'--'),('C','C',BLUE,'-'),('C_no_mass_ratios','C without ratios',ORANGE,'-.')]:
        rs=select(roc,model=model,split='validation'); auc=float(select(metrics,model=model,split='validation',channel='inclusive')[0]['auc'])
        axs[0].plot(array(rs,'background_efficiency'),array(rs,'signal_efficiency'),label=f'{label} ({auc:.3f})',color=col,ls=style)
    axs[0].plot([0,1],[0,1],color='#aaa',lw=.7); axs[0].set(xlabel='Background efficiency',ylabel='Signal efficiency',xlim=(0,1),ylim=(0,1)); axs[0].legend(frameon=False,loc='lower right')
    scores=pq.read_table(ROOT/'models/bdt_training/event_scores.parquet').to_pydict()
    for dataset,label,color in [('ttH',r'$t\bar tH$ MC',BLUE),('continuum_control','Photon control',GRAY)]:
        score=np.array([v for v,g,s in zip(scores['score_C'],scores['dataset'],scores['split']) if g==dataset and s=='test'])
        assert len(score)>0
        axs[1].hist(score,bins=np.linspace(0,1,21),weights=np.ones(len(score))/len(score),histtype='step',label=label,color=color,lw=1.6)
    axs[1].set(xlabel='BDT C score',ylabel='Fraction / bin',xlim=(0,1)); axs[1].legend(frameon=False); save(fig,'figure_03_bdt_performance')

def figure4():
    scan=rows('results/category_optimization/category_scan.csv'); summary=js('results/category_optimization/category_summary.json'); fig,axs=plt.subplots(1,2,figsize=(7.2,3.15))
    for model,label,col,ls in [('C','C',BLUE,'-'),('C_no_mass_ratios','C without ratios',ORANGE,'--')]:
        rs=[r for r in select(scan,model=model) if r['combined_z_asimov'] and r['passes_scan_requirements'].lower()=='true']
        axs[0].plot(array(rs,'threshold'),array(rs,'combined_z_asimov'),color=col,ls=ls,label=label)
        best=summary['models'][model]; axs[0].scatter(best['threshold'],best['combined_z_asimov'],color=col,s=22,zorder=4)
    cut=summary['models']['C']['threshold']; axs[0].axvline(cut,color=BLUE,ls=':',lw=1); axs[0].legend(frameon=False,loc='upper left'); axs[0].set(xlabel='BDT score threshold',ylabel=r'Expected counting $Z_A$',xlim=(0,1))
    rs=select(rows('results/category_optimization/sideband_counts.csv'),model='C',region='tight_sideband',channel='inclusive',mass_region='bin'); x=(array(rs,'mass_low_gev')+array(rs,'mass_high_gev'))/2; y=array(rs,'high_fraction')
    axs[1].axvspan(120,130,color='#eee',zorder=0); axs[1].errorbar(x,y,yerr=[y-array(rs,'wilson_95_low'),array(rs,'wilson_95_high')-y],xerr=2.5,fmt='o',ms=4,color=GRAY,capsize=2,label='Tight sidebands (95% CI)'); axs[1].axhline(51/935,color=BLUE,ls='--',label='Sideband mean'); axs[1].set(xlabel=r'$m_{\gamma\gamma}$ [GeV]',ylabel='High-score fraction',xlim=(105,160),ylim=(0,.2)); axs[1].legend(frameon=False,loc='upper left'); save(fig,'figure_04_categories_mass_sculpting')

def frozen_fit():
    core=import_module('12_observed_fits'); obs=js('results/observed_fits/summary.json')
    assert core.frozen_configuration()==core.read_json(core.FREEZE)
    assert core.digest(core.FREEZE)==obs['freeze_sha256']
    assert core.digest(RESULTS/'observed_fits/collision_spectra.csv')==obs['shared_spectra_sha256']
    like,modes=core.detector_coupling.load_fit(core.DETECTOR,core.coupling_code)
    spectra=rows('results/observed_fits/collision_spectra.csv'); counts=array(spectra,'observed_count')
    sys=core.systematics; scales=sys.mu_scales(obs['mu_ttH']['best_fit'],modes); fit=like.fit_spectrum(scales,counts,np.zeros(len(like.records))); v=fit.x; end_rate=like.n_cont+like.n_rates; end_shape=end_rate+2
    background=like.model.prediction(like.model.nominal+v[:like.n_cont]*like.cont_scale,0.,fixed_higgs=np.zeros_like(counts))[0].reshape(2,-1)
    templates=like.nominal.copy()
    for i,shape in enumerate(like.shapes): templates[i,0,:]=like.signal_total[i]*sys.gaussian_morph(like.model.edges,shape,v[end_rate+i])[0]
    components=templates*(scales*np.exp(like.rate@v[like.n_cont:end_rate]))[:,:,None]; spur=like.bias_shape*v[end_shape:,None]
    total=background+spur+components.sum(axis=1); np.testing.assert_allclose(total.ravel(),like.prediction(v,scales)[0]); np.testing.assert_allclose(like.fit_spectrum(sys.mu_scales(0.,modes),counts,np.zeros(len(like.records))).fun*2-2*fit.fun,obs['mu_ttH']['q0'],rtol=1e-5)
    records=[]
    for i,category in enumerate(('low','high')):
        for j,r in enumerate(select(spectra,category=category)):
            records.append(dict(**r,continuum=float(background[i,j]),spurious=float(spur[i,j]),ttH=float(components[i,0,j]),other_higgs=float(components[i,1:,j].sum()),total=float(total[i,j])))
    write_csv(DATA/'postfit_mass_components.csv',records)
    return records

def figure5(records):
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.35))
    for ax,category in zip(axs,('low','high')):
        rs=select(records,category=category); lo=array(rs,'mass_low_gev'); hi=array(rs,'mass_high_gev'); width=hi-lo; edges=np.r_[lo,hi[-1]]; n=array(rs,'observed_count'); b=array(rs,'continuum')+array(rs,'spurious'); h=array(rs,'other_higgs'); s=array(rs,'ttH')
        ax.stairs(b/width,edges,color=GRAY,ls='--',label='Continuum + bias'); ax.stairs(h/width,edges,color=ORANGE,ls=':',label='Other Higgs'); ax.stairs(s/width,edges,color=BLUE,ls='-.',label=r'$t\bar tH$'); ax.stairs((b+h+s)/width,edges,color=GREEN,label='Total fit',lw=1.8)
        lower=np.zeros_like(n); positive=n>0; lower[positive]=chi2.ppf(.158655,2*n[positive])/2; upper=chi2.ppf(.841345,2*(n+1))/2
        ax.errorbar((lo+hi)/2,n/width,yerr=[(n-lower)/width,(upper-n)/width],xerr=width/2,fmt='o',ms=3,color='black',capsize=1.5,label='Collision data',zorder=5)
        ax.set(title=f'{category.capitalize()} BDT score',xlabel=r'$m_{\gamma\gamma}$ [GeV]',ylabel='Events / GeV',xlim=(105,160)); ax.set_ylim(bottom=min(0,ax.get_ylim()[0] if np.any(b<0) else 0))
    axs[0].legend(frameon=False,fontsize=7); save(fig,'figure_05_observed_mass_spectra')

def figure6():
    expected=rows('results/blinded_detector_fit/mu_profile.csv'); observed=select(rows('results/observed_fits/profiles.csv'),parameter='mu_ttH'); fig,ax=plt.subplots(figsize=(5.3,3.5)); ax.plot(array(expected,'mu_ttH'),array(expected,'with_jer'),color=BLUE,ls='--',label='Expected (SM Asimov)'); ax.plot(array(observed,'value'),array(observed,'twice_delta_nll'),color=GRAY,label='Observed'); ax.axhline(1,color='#999',ls=':'); ax.axhline(3.841459,color='#999',ls=':'); ax.text(4.12,1,'68%',va='center',fontsize=8); ax.text(4.12,3.841459,'95%',va='center',fontsize=8); ax.set(xlim=(0,4.4),ylim=(0,6),xlabel=r'$\mu_{t\bar tH}$',ylabel=r'$-2\Delta\ln\mathcal{L}$'); ax.legend(frameon=False,loc='upper left'); save(fig,'figure_06_signal_strength_profile')

def figure7():
    exp=rows('results/blinded_detector_coupling/kappa_profile.csv'); obs=select(rows('results/observed_fits/profiles.csv'),parameter='kappa_t'); thresh=rows('results/blinded_detector_coupling/kappa_calibrated_thresholds.csv'); fig,ax=plt.subplots(figsize=(7.2,3.7)); ax.plot(array(exp,'kappa_t'),array(exp,'twice_delta_nll'),color=BLUE,ls='--',label='Expected (SM Asimov)'); ax.plot(array(obs,'value'),array(obs,'twice_delta_nll'),color=GRAY,label='Observed');
    for level,col in [('68',GREEN),('95',ORANGE)]:
        rs=sorted(select(thresh,level=level),key=lambda r:float(r['kappa_t'])); ax.plot(array(rs,'kappa_t'),array(rs,'cutoff_q'),color=col,ls=':',label=f'{level}% toy threshold')
    ax.set(xlim=(-1.6,7.3),ylim=(0,6.6),xlabel=r'$\kappa_t$',ylabel=r'$-2\Delta\ln\mathcal{L}$'); ax.legend(frameon=False,ncol=2,loc='upper center'); save(fig,'figure_07_top_yukawa_profile')

def write_csv(path,records):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)

def table(name,headers,records,caption):
    write_csv(TAB/f'{name}.csv',[dict(zip(headers,r)) for r in records])
    def esc(s): return str(s).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
    lines=[r'\begin{table*}[t]',r'\centering',r'\small',r'\caption{'+esc(caption)+'}',r'\label{tab:'+name.replace('_','-')+'}',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\hline', ' & '.join(map(esc,headers))+r' \\',r'\hline']
    lines.extend(' & '.join(map(esc,r))+r' \\' for r in records); lines += [r'\hline',r'\end{tabular}',r'\end{table*}']; (TAB/f'{name}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def tables():
    extraction=js('data/processed/events/run_summary.json')['files']; sample=[r for r in extraction if r['group']=='nominal-mc']; order=['ttH','ggH','VBF','W+H','W-H','ZH','ggZH','tHjb','tWH']; by={r['mode']:r for r in sample}
    rec=[['Collision data','2015–2016',f"{sum(r['entries_written'] for r in extraction if r['group']=='data'):,}",'--','--','--']]
    for p in order:
        r=by[p]; n=r['normalization_constants']; rec.append([p,r['dsid'],f"{r['entries_written']:,}",f"{n['xsec']:.5g}",f"{n['kfac']:.5g}",f"{n['filteff']:.5g}"])
    table('table_01_samples',['Sample','DSID/period','Skim entries','Cross section [pb]','k factor','Filter efficiency'],rec,'Collision data at 36.1 inverse fb and nominal Higgs MC samples. Cross sections and filter factors are the stored normalization inputs.')
    cut=rows('data/processed/selected_events/cutflow.csv'); rec=[]
    for stage,label in [('input','GamGam skim'),('two_quality_photons','Two quality photons'),('diphoton_mass_window','105–160 GeV'),('photon_pt_over_mass','Photon pT/m cuts'),('at_least_one_bjet','At least one b-tag (70%)'),('top_preselection','Top preselection')]:
        rs=select(cut,stage=stage); data=select(rs,process='collision')[0]; sig=select(rs,process='ttH')[0]; other=sum(float(r['sumw']) for r in rs if r['sample_group']=='nominal-mc' and r['process']!='ttH'); rec.append([label,f"{int(data['entries']):,}",f"{int(sig['entries']):,}",f"{float(sig['sumw']):.3f}",f'{other:.3f}'])
    table('table_02_cutflow',['Selection','Data entries','ttH MC entries','ttH weighted','Other Higgs weighted'],rec,'Sequential selection using signed base MC weights, before detector scale factors.')
    model=js('models/bdt_training/training_summary.json')['models']; metrics=rows('models/bdt_training/metrics.csv'); rec=[]
    for p,label in [('A','A'),('B','B'),('C','C'),('C_no_mass_ratios','C without mass ratios')]:
        v=select(metrics,model=p,split='validation',channel='inclusive')[0]; test=select(metrics,model=p,split='test',channel='inclusive'); rec.append([label,len(model[p]['features']),f"{float(v['auc']):.4f}",f"{float(v['balanced_logloss']):.4f}",f"{float(test[0]['auc']):.4f}" if test else '--'])
    table('table_03_bdt_models',['Model','Features','Validation AUC','Validation log loss','Test AUC'],rec,'Classifier ablation on the common split. Only the selected model C was evaluated on the held-out test set.')
    nuis=rows('results/blinded_detector_fit/nuisance_inputs.csv'); rec=[]
    for key,label in [('luminosity','Integrated luminosity'),('diphoton_branching_fraction','Diphoton branching fraction'),('inclusive_ttH_rate','ttH production'),('inclusive_tH_rate','tH production'),('inclusive_ggH_rate','ggH production'),('inclusive_VBF_rate','VBF production'),('inclusive_WH_rate','WH production'),('inclusive_ZH_rate','ZH production'),('inclusive_ggZH_rate','ggZH production')]:
        r=select(nuis,nuisance=key)[0]; rec.append([label,1,f"{float(r['relative_up_1sigma'])*100:.2f}%",'Correlated rate'])
    rec.extend([['Finite MC yields',18,'4.0–100%; ttH 9.5/6.5%','Per process and category'],['Signal template shape',2,'Low/high mean: -0.266/-0.136 GeV','Gaussian mean and width'],['Continuum modeling bias',2,'14.0 / 1.75 events','Additive signal-shaped term'],['Jet energy resolution',2,'Two replayed variations','Correlated yield effects'],['Total',33,'--','Unit-Gaussian constraints']])
    table('table_04_systematics',['Source','Nuisances','One-sigma input','Treatment'],rec,'Available frozen fit uncertainties; low/high values follow the BDT categories. Continuum parameters are freely profiled.')
    cat=js('results/category_optimization/category_summary.json'); c=cat['models']['C']; base=js('report/data/photon_baseline.json'); selected=base['selected']; signal=selected['ttH']['peak_mc']; continuum=base['continuum_transfer']*(selected['collision']['lower']+selected['collision']['upper']); bg=continuum+sum(v['peak_mc'] for p,v in selected.items() if p not in ('ttH','collision'))
    def counting(s,b): return math.sqrt(max(0,2*((s+b)*math.log1p(s/b)-s)))
    def count_row(label,ss,bb): return [label,f'{sum(ss):.3f}',f'{sum(bb):.3f}',f'{math.sqrt(sum(counting(s,b)**2 for s,b in zip(ss,bb))):.3f}',f'{1/math.sqrt(sum(s*s/(s+b) for s,b in zip(ss,bb))):.3f}','Counting']
    scores=pq.read_table(ROOT/'models/bdt_training/event_scores.parquet',columns=['dataset','m_yy','score_C','weight_base']).to_pydict()
    mass=np.asarray(scores['m_yy']); signal_mask=(np.asarray(scores['dataset'])=='ttH') & (mass>=120) & (mass<130); weights=np.asarray(scores['weight_base']); high=np.asarray(scores['score_C'])>=c['threshold']
    ss=[float(weights[signal_mask & ~high].sum()),float(weights[signal_mask & high].sum())]; bb=[c['low_resonant']+c['low_continuum'],c['high_resonant']+c['high_continuum']]
    rec=[count_row('Diphoton only',[signal],[bg]),count_row('Top preselection',[sum(ss)],[sum(bb)]),count_row('High BDT only',ss[1:],bb[1:]),count_row('Both BDT categories',ss,bb)]
    assert math.isclose(sum(ss),weights[signal_mask].sum(),rel_tol=1e-12)
    bins=rows('results/blinded_detector_fit/mass_model/mass_model_bins.csv'); observed=rows('results/observed_fits/collision_spectra.csv'); yields=[]
    for category in ('low','high'):
        rs=[r for r in select(bins,category=category) if r['blinded'].lower()=='true']; s=sum(array(rs,'ttH_sm')); h=sum(array(rs,'other_higgs_sm')); b=sum(array(rs,'continuum_exponential_quadratic' if category=='low' else 'continuum_exp')); data=select(observed,category=category); peak=sum(int(r['observed_count']) for r in data if r['window']=='peak'); side=sum(int(r['observed_count']) for r in data if r['window']=='sideband'); yields.append((s,h,b,peak,side))
    detector=js('results/blinded_detector_fit/summary.json')['mu_ttH']; s=sum(y[0] for y in yields); b=sum(y[1]+y[2] for y in yields)
    for key,label in [('statistical_only','Mass fit (statistics only)'),('with_jer','Mass fit (all systematics)')]:
        r=detector[key]; lo,hi=r['intervals']['68']; rec.append([label,f'{s:.3f}',f'{b:.3f}',f"{r['expected_significance']:.3f}",f'{(hi-lo)/2:.3f}','Profile'])
    table('table_05_stepwise_sensitivity',['Stage','Signal','Background','Expected Z','Expected mu precision','Metric'],rec,'Expected sensitivity in the 120–130 GeV signal window. Counting rows use fixed-background Asimov significance and local Fisher errors with full signed base MC weights; mass-fit rows use detector-updated templates and profiled 68% half-widths.')
    rec=[[name,f'{y[0]:.3f}',f'{y[1]:.3f}',f'{y[2]:.3f}',f'{y[0]/(y[1]+y[2]):.3f}',y[3],y[4]] for name,y in zip(('Low','High'),yields)]
    table('table_06_category_yields',['BDT category','ttH SM','Other Higgs','Continuum','S/B','Observed peak','Observed sidebands'],rec,'Prefit SM expectations and observed counts after unblinding. Peak yields cover 120–130 GeV; sidebands cover 105–120 and 130–160 GeV.')

if __name__=='__main__':
    records=frozen_fit()
    figure1(); figure2(); figure3(); figure4(); figure5(records); figure6(); figure7(); tables()
    print('Generated seven PDF/PNG figures and six CSV/LaTeX tables.')


