# Physics 129 Final Project — Measuring the Higgs–top Yukawa Interaction

Use 2015–2016 ATLAS proton–proton collision data at $\sqrt{s}=13$ TeV to measure the $t\bar tH$ signal strength and constrain the scalar top Yukawa coupling through $H\to\gamma\gamma$. The complete course collision dataset corresponds to approximately $36\ \mathrm{fb}^{-1}$ (36.1 in the course examples). The full course GamGam selection, analysis, frozen observed fits, and report assets are complete.

## Course requirements and submission

The bCourses assignment is authoritative. The supplied assignment capture and version 1.1 of the requirements, amended December 3, 2026, specify one submission by **Friday, December 18, 2026, at 11:59 p.m. as displayed in bCourses**. Upload the report and a separate tar archive of the computational artifacts (including scripts, plots, and tables, with raw data excluded) directly to the bCourses assignment. The report is graded and the archive supports it. The APS/Overleaf template is recommended, and Google Docs is also permitted. [Course requirements](References/Documents/main_v2.pdf) · [bCourses assignment capture](References/Documents/Screenshot_11-12-2026_133148_bcourses.berkeley.edu.jpeg)

The report must be self-contained and have four sections.

1. **Introduction** reviews the underlying physics and relevant literature.
2. **Method** explains the measurement design and implementation in the student's own words.
3. **Results** presents the numerical and statistical findings, including profile likelihood scans and intervals, $t\bar tH$ significance, and the change in sensitivity across analysis stages.
4. **Conclusion** states what was measured and interprets the result and its uncertainty.

The December 3 amendment permits groups of up to two. Each student submits their own report and artifacts and remains individually responsible for delivering them by the deadline. List the partner as a coauthor if working in a group. Disclose any AI-tool use in the report and follow the course rules on attribution and plagiarism. Maintain a record of AI assistance, what the student reviewed, and how results were validated. [December 3 amendment, p. 5](References/Documents/main_v2.pdf#page=5)

### Grading checklist

The report is evaluated on research and application of methods covering each of the 15 points in §VI. [Grading criteria, pp. 3–4](References/Documents/main_v2.pdf#page=3)

| # | Criterion to demonstrate |
|---:|---|
| 1 | Experimental signatures of Higgs production and decay |
| 2 | What backgrounds are and how they are accounted for |
| 3 | Identifying background processes from signal-like signatures |
| 4 | Relationships among coupling strength, cross section, and event rate |
| 5 | Cross-section and decay-rate dependence on multiple couplings |
| 6 | Differential cross sections and distributions of observables |
| 7 | The role of Monte Carlo simulation |
| 8 | Event selection and the tradeoff between background rejection and signal efficiency |
| 9 | The relationship among central value, uncertainty, and significance |
| 10 | Categories with different signal-to-background ratios and their effect on sensitivity |
| 11 | Targeted selection using top-quark decay products |
| 12 | Machine learning for event selection and categorization |
| 13 | Log-likelihood measurement of parameters and their uncertainties |
| 14 | Determination of systematic uncertainties, including signal and background modeling |
| 15 | Statistical independence of optimization and testing samples |

## Physics and references

In the Standard Model, $y_t=\sqrt{2}m_t/v$, with $v\approx246$ GeV and $y_t$ of order one. Producing the Higgs in association with a top-quark pair directly probes the top Yukawa vertex. Its diphoton decay produces a narrow peak near 125 GeV. Other Higgs production modes also populate the peak, and processes such as prompt diphoton production with jets and events with jets misidentified as photons contribute to a smooth continuum. The top quarks give additional discriminants through $t\to Wb$, including $b$-tagged jets, jets from hadronic $W$ decays, and charged leptons and missing transverse momentum from leptonic $W$ decays. Selection efficiencies and the differential distributions of those observables help isolate $t\bar tH$.

For a given selection the expected signal yield is $N_s=\sigma_{t\bar tH}\mathcal B_{\gamma\gamma}\epsilon\mathcal L$, with $\epsilon$ from simulation. The first fit measures the ratio of the $t\bar tH$ diphoton rate to its SM prediction. The second fit varies $\kappa_t=y_t/y_t^{\rm SM}$, including the resulting changes to Higgs production and branching fractions.

- The course permits the smaller instructor skim or original ATLAS Open Data files and asks for a defensible likelihood measurement and a demonstrated sensitivity comparison. The implementation below is a project plan, subject to data inspection and user approval of revisions. [Course requirements](References/Documents/main_v2.pdf)
- Haichen Wang's 2019 presentation shows the object-based discrimination strategy, a control sample with reversed photon-quality requirements, separate hadronic and leptonic BDTs, score categories, and the mass fit on $139\ \mathrm{fb}^{-1}$. Use these as methodological examples. The present plan uses one inclusive classifier, two initial categories, and a smaller course dataset. Published rates and significances provide context for the report. [ATLAS presentation](References/Documents/ATL-PHYS-SLIDE-2019-097.pdf)
- Jennet Elizabeth Dickinson's dissertation covers the resolved coupling framework, object definitions, validation machinery, and the ATLAS $t\bar tH$ diphoton analysis. The page ranges below are printed thesis pages (add 21 for the PDF page index counted from 1). [Dickinson thesis](References/Documents/CERN-THESIS-2020-043.pdf)

| Thesis sections | Printed pages | Relevance |
|---|---:|---|
| §2.2.2 | 11–12 | Fermion masses and Yukawa interactions |
| §2.3 | 12–21 | Higgs production and decays, resolved coupling coefficients in Tables 2.2–2.4 |
| Ch. 4 | 39–47 | Photon, lepton and jet reconstruction, flavor tagging, and missing transverse momentum |
| Ch. 5 | 48–57 | Data, simulated samples, and continuum control samples |
| Ch. 6 | 58–71 | Signal and continuum mass models, spurious signal, likelihood, Asimov data, and nuisances |
| Ch. 7 | 72–80 | Classifier training and evaluation |
| Ch. 8 | 81–96 | Top-candidate reconstruction and assignment validation |
| Ch. 9 | 97–117 | Preselection, discriminants, categories, and background composition |
| §10.2 | 124–130 | Full Run 2 diphoton fit and systematics, with categories developed on 79.8 fb$^{-1}$ |
| App. D | 199–219 | BDT hyperparameters, sample size, package comparisons, and multiclass studies |

The supplied references use different analysis choices and data volumes. The thesis describes a dedicated top-reconstruction BDT, separate hadronic and leptonic event classifiers, four hadronic plus three leptonic categories, and a double-sided Crystal Ball signal model. This project starts with combinatorial top reconstruction, one inclusive high-level classifier, two categories, and Gaussian signal shapes. Treat the published central value and significance as benchmarks for interpreting the final report. Select cuts, classifiers, and shapes using independent validation and the expected sensitivity of the course dataset. [Thesis, chapters 8–10](References/Documents/CERN-THESIS-2020-043.pdf#page=102)

### Reuse from course examples

| Material | Methods to adapt into Python functions |
|---|---|
| [HW1, problem 5](References/Code/HW/HW1) | Four-vectors from collider coordinates and two- and three-body invariant masses. Use calibrated energies or massive four-vectors where appropriate. |
| [HW3, question 5 and Python script](References/Code/HW/HW3) | Inspect ROOT keys, trees, entries, and types with uproot. Use Awkward arrays for jagged objects, common indices for aligned per-event $p_T$ sorting, and explicit input/output arguments. Retain full selected collections for multiplicities and reconstruction. Represent undefined classifier inputs with NaN. |
| [HW7](References/Code/HW/HW7) | Seeded splits before fitting, train/test score comparisons, ROC/AUC, and working-point diagnostics. The homework uses scikit-learn gradient boosting. The project uses XGBoost and chooses working points by expected fit sensitivity. |
| [HW8](References/Code/HW/HW8) | Four-vector recombination, jet kinematics, wrapped azimuthal geometry, $\eta$-$\phi$ displays and transverse-plane plots. Use the ATLAS reconstructed jets and adapt the kinematic and plotting conventions. |
| [b-tagged diphoton skim](References/Code/Data/physics129_hyy_bjet.ipynb) | Manifest-driven sample inventory, example diphoton reconstruction and MC normalization. Its illustrative signal overlay scales MC by 20. Use physical weights for yield predictions. |
| [Original ATLAS files](References/Code/Data/physics129_hyy_original.ipynb) | Dataset provenance, file sizes and checksums, chunked uproot reads, and a demonstration of photon and b-tag selection. Confirm the actual release schema and branch definitions. |

The homework fixtures include kinematic CSVs, a ttbar ROOT file and flattened NumPy array, a synthetic classifier sample, shower-shape CSVs and simulated event CSVs. Use them as examples. Analysis samples require their own provenance and normalization.

## Planned analysis

### Data inventory and event processing

The project starts from the original 2025 ATLAS GamGam release using the notebook's full course selection. All 16 collision files (9.86 GB) are in data/raw/collision. The 26 Higgs MC files (0.88 GB) are in data/raw/mc, comprising nine nominal and seventeen alternative samples. Treat alternatives as comparisons or variations of the relevant nominal process. GamGam selects events with at least two photons of transverse momentum at least 25 GeV and is upstream of the instructor's b-tag requirement. A baseline before the ATLAS diphoton skim would need suitable inclusive ntuples. Find representative continuum MC or an independent experimental background control sample separately. [Verified download manifest](data/metadata/atlas_gamgam_manifest.json) · [CERN collision record](https://opendata.cern.ch/record/93915) · [CERN simulation record](https://opendata.cern.ch/record/93922)

The manifest records dataset IDs, source records and DOIs, local paths, sizes, and the CERN Adler-32 checksums. Next, inventory periods and event coverage, trees, entry counts, branch types and units, skim requirements, generator-weight sums, cross sections, efficiencies, scale factors, and the applicability of variation samples. Use the luminosity corresponding to the actual collision periods and any independent random subsample reserved for measurement.

Read ROOT with uproot and Awkward and use vector or equivalent validated four-vector operations. Keep one observation per collision or simulated event, with identifiers suitable for grouping duplicates and correlated versions. Retain the process, split, $m_{\gamma\gamma}$, and physical weights as metadata. Build the BDT matrix from an explicit feature allowlist. Convert energies, momenta and masses consistently to GeV at extraction, handling azimuth in radians. Track units and retain source identifiers for auditing.

### MC normalization

Use the full generated sample's normalization, preserving signs for physical predictions.

$$
w_i^{\rm phys} =
\frac{\mathcal L \sigma_{\rm eff}}{\sum_{\rm generated}w_j^{\rm gen}}\,
w_i^{\rm gen}\prod_k SF_{ik}.
$$

Use matching luminosity and cross-section units. Reconcile branching fractions, filter efficiencies, $k$-factors and scale factors with their branch definitions so each enters once. The skim example uses $\mathcal L_{\mathrm{pb}^{-1}}\,\mathrm{mcWeight}\,\mathrm{xsec}\,\mathrm{kfac}\,\mathrm{filteff}/\mathrm{sum\_of\_weights}$ for its nominal samples. Verify which scale factors apply and preserve full-sample generator sums after skimming. Keep signed physical weights separate from nonnegative training weights. For independent MC subsets used in yield forecasts, document any split-fraction scaling needed to predict the full sample luminosity without double counting.

### Physics preselection

Target two identified, isolated photons inside the accepted pseudorapidity region, $105<m_{\gamma\gamma}<160$ GeV, and leading and subleading $p_T/m_{\gamma\gamma}>0.35$ and $>0.25$, respectively. Confirm acceptance, trigger or skim effects, object quality, and object overlap conventions from the actual release. Document threshold and boundary conventions and compare them with the supplied skims before applying selection.

| Requirement | Hadronic | Leptonic |
|---|---:|---:|
| Selected electrons or muons | 0 | $\ge1$ |
| Selected jets | $\ge3$ | $\ge1$, satisfying the b-jet requirement |
| b-tagged jets | $\ge1$ | $\ge1$ |

Use the course skim's fixed 70% b-tag working point (`jet_btag_quantile >= 4`). Combine both signatures for **one inclusive XGBoost classifier per feature experiment**. Record unweighted and weighted cutflows by process and signature.

### Feature definitions

Rank objects by decreasing $p_T$ within each selected collection. The proposed 25 features are provisional pending branch and coverage checks. Use NaN when a quantity is physically undefined, including absent ranked objects, unavailable candidates, or degenerate ratios. Track sample-wide branch unavailability separately when deciding which features can be compared. Exclude $m_{\gamma\gamma}$ itself and test mass sculpting by score and category, especially from mass-normalized features.

| # | Feature | Definition |
|---:|---|---|
| 1 | n_jets | Count of selected jets |
| 2 | n_bjets | Count of selected b-tagged jets |
| 3 | n_leptons | Count of selected electrons and muons |
| 4 | ht_jets | Scalar sum of selected jet $p_T$ |
| 5 | met | Missing transverse momentum magnitude |
| 6 | ht_bjets | Scalar sum of selected b-jet $p_T$ |
| 7 | ht_bjets_fraction | ht_bjets divided by ht_jets |
| 8 | jet1_pt | Leading jet $p_T$ |
| 9 | jet2_pt | Subleading jet $p_T$ |
| 10 | bjet1_pt | Leading b-jet $p_T$ |
| 11 | bjet2_pt | Subleading b-jet $p_T$ |
| 12 | lepton1_pt | Leading selected lepton $p_T$ |
| 13 | lepton2_pt | Subleading selected lepton $p_T$ |
| 14 | photon1_pt_over_mgg | Leading photon $p_T/m_{\gamma\gamma}$ |
| 15 | photon2_pt_over_mgg | Subleading photon $p_T/m_{\gamma\gamma}$ |
| 16 | diphoton_pt_over_mgg | Diphoton system $p_T/m_{\gamma\gamma}$ |
| 17 | diphoton_eta | Diphoton system pseudorapidity |
| 18 | deltaR_bb | $\Delta R$ between the two leading b-jets |
| 19 | deltaR_min_diphoton_bjet | Smallest $\Delta R$ between the diphoton system and a selected b-jet |
| 20 | deltaR_min_lepton_bjet | Smallest $\Delta R$ over selected lepton and b-jet pairs |
| 21 | best_mjj | Hadronic $W$ candidate mass from the best jet assignment |
| 22 | best_mbjj | Hadronic top candidate mass from the same assignment |
| 23 | lepton_met_mt | Transverse mass from the leading lepton and missing transverse momentum |
| 24 | sphericity | Sphericity of selected jet momenta |
| 25 | aplanarity | Aplanarity of selected jet momenta |

Use $\Delta R=\sqrt{(\Delta\eta)^2+(\Delta\phi)^2}$ with wrapped $\Delta\phi$. For hadronic reconstruction, enumerate one b-tagged jet and two distinct non-b-tagged jets and keep both masses from the combination minimizing

$$
\chi^2=(m_{jj}-m_W)^2/\sigma_W^2+(m_{bjj}-m_t)^2/\sigma_t^2 .
$$

Use mass targets of 80.38 and 172.5 GeV and assignment scales of 25 and 35 GeV for the W and top terms, respectively. These are reference values for ranking triplets. Keep both masses from the same winning triplet, break exact ties by the original jet indices, and use NaN when a candidate is undefined. This combinatorial reconstruction supplies features to the inclusive BDT. [ATLAS jet calibration study, Eq. 2](https://link.springer.com/article/10.1140/epjc/s10052-026-15692-2)

The initial leptonic reconstruction uses

$$
m_T^{\ell,\mathrm{miss}}=\sqrt{2p_T^\ell E_T^{\mathrm{miss}}[1-\cos(\Delta\phi_{\ell,\mathrm{miss}})]}.
$$

For the event shapes, form $M^{ab}=\sum_j p_j^ap_j^b/\sum_j|\mathbf p_j|^2$ from selected jet three-momenta. Order the eigenvalues $\lambda_1\ge\lambda_2\ge\lambda_3$. Then $\mathcal S=3(\lambda_2+\lambda_3)/2$ and $\mathcal A=3\lambda_3/2$.

### Classifier training, evaluation, and categories

Train a binary XGBClassifier with nominal $t\bar tH$ diphoton MC as positive and the one-tight, both-loose-ID collision control as negative. Use a reproducible event-level 60/20/20 training/validation/test split within each class and selection channel. Every partition contains both simulated signal and collision control events. Group any versions or duplicates of an event together and reuse the assignments for every feature set. Fit on training events, use validation for early stopping and feature selection, and use the held-out test for final classification metrics. Apply the classifier to the other nominal Higgs MC and preserve each production label for yields and templates. Use tight collision sidebands to check continuum transfer and the tight collision mass spectra for the fit. Document event-key overlap, any collision subsampling, effective luminosity, and corresponding MC normalization. Keep nonnegative training weights and signed physical weights in separate columns.

| XGBClassifier parameter | Starting value |
|---|---|
| objective | binary:logistic |
| eval_metric | logloss |
| n_estimators | 500 |
| max_depth | 3 |
| learning_rate | 0.05 |
| min_child_weight | 5 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| reg_alpha | 0 |
| reg_lambda | 1 |
| tree_method | hist |
| early_stopping_rounds | 30 |
| random_state | 42 |

- **BDT-A** uses the basic multiplicities and kinematics (features 1–17).
- **BDT-B** adds the reconstructed $W$ and top observables (21–23).
- **BDT-C** adds the angular and event-shape observables (18–20 and 24–25).

Use consistent splits for the ablation studies. Compare training and validation loss, train/test score distributions, ROC/AUC, signal efficiency and background rejection, feature importance, expected process yields, mass sculpting, expected significance, and expected $\mu_{t\bar tH}$ uncertainty. Choose one inclusive classifier for the measurement using expected physics sensitivity.

Start with two mutually exclusive retained score categories of higher and lower purity, with optional rejection at low score. Select boundaries on validation data. Use $S$ for expected $t\bar tH$ and $B$ for continuum plus resonant non-$t\bar tH$ yields in a documented mass window. For screening thresholds with known background, compute

$$
Z_A=\sqrt{2[(S+B)\ln(1+S/B)-S]}, \qquad
Z_{\rm combined}=\sqrt{\sum_c Z_{A,c}^2}
$$

for independent categories. The final sensitivity criterion is the expected signal-strength uncertainty from an Asimov likelihood fit. Retain only categories with adequate support to constrain the background and validate the mass model.

### Mass model and signal-strength fit

For each category, model $t\bar tH$, resonant non-$t\bar tH$ Higgs backgrounds, and continuum separately. Start with an MC-fitted Gaussian for the signal, with a double-sided Crystal Ball as a candidate if supported by simulated statistics and resolution. Model non-$t\bar tH$ processes with their predicted mass templates or justified grouped shapes. Begin with an exponential continuum, compare smooth alternatives, and check spurious signal using background-only templates or control samples checked against sidebands.

Use a simultaneous binned Poisson likelihood integrating the shapes over each bin. For category $c$, bin $i$, and nuisance parameters $\boldsymbol\theta$,

$$
\nu_{ci}(\mu,\boldsymbol\theta)=\mu_{t\bar tH}s_{ci}(\boldsymbol\theta)
+h_{ci}(\boldsymbol\theta)+b_{ci}(\boldsymbol\theta),
\qquad
\mathrm{NLL}=\sum_{ci}[\nu_{ci}-n_{ci}\ln\nu_{ci}]
-\sum_k\ln C_k(\theta_k).
$$

Use a common $\mu_{t\bar tH}$, nominal non-$t\bar tH$ Higgs rates with applicable nuisances, and category-specific continuum normalizations and shapes. Validate positivity of expected counts, fit convergence, binning stability, and recovery of injected parameters on Asimov datasets before unblinding. Report the fiducial selection and compute the measured inclusive $\sigma_{t\bar tH}\mathcal B_{\gamma\gamma}$ by multiplying the fitted rate ratio by the corresponding SM rate used for normalization, with the documented acceptance and efficiency.

### Separate coupling fit

Assume a purely scalar top Yukawa interaction, other coupling modifiers fixed at unity, and no additional Higgs decay modes or new loop particles. Let $k=\kappa_t$. The starting partial-width ratios and SM branching fractions come from Dickinson Tables 2.2 and 2.4 (printed pp. 18, 20). The resolved production coefficients come from Table 2.3 (p. 20). [Thesis tables](References/Documents/CERN-THESIS-2020-043.pdf#page=39)

$$
\begin{aligned}
R_{\gamma\gamma}(k)&=(1.59+0.07 k^2-0.67k)/0.99,\\
R_{gg}(k)&=1.11 k^2+0.01-0.12k,\\
R_{Z\gamma}(k)&=1.12-0.12k,\\
R_H(k)&=1+0.0856[R_{gg}(k)-1]+0.00228[R_{\gamma\gamma}(k)-1]+0.00155[R_{Z\gamma}(k)-1],\\
\mathcal B_{\gamma\gamma}(k)&=\mathcal B_{\gamma\gamma}^{\rm SM}\,R_{\gamma\gamma}(k)/R_H(k).
\end{aligned}
$$

The other partial-width ratios are initially unity. Table 2.2 gives the starting SM diphoton branching fraction $\mathcal B_{\gamma\gamma}^{\rm SM}=0.00228$. $R_{gg}$ is a decay-width ratio and $R_{\rm ggF}$ below is a production ratio.

| Production process | $R_p(k)$ |
|---|---|
| $t\bar tH$ | $k^2$ |
| ggF | $(1.04 k^2+0.002-0.04k)/1.002$ |
| VBF | $1$ |
| $WH$ | $1$ |
| Quark-initiated $ZH$ | $1$ |
| Gluon-initiated $ZH$ | $(2.46+0.46k^2-1.90k)/1.02$ |
| $b\bar bH$ | $1$ |
| $tHjb$ | $2.63k^2+3.58-5.21k$ |
| $tWH$ | $2.91k^2+2.31-4.22k$ |

The extra denominators restore unity at $k=1$ after rounding in the tables. Script 10 checks nonnegative production rates and partial widths and a positive total width. The rounded diphoton formula becomes negative for approximately $4.351<k<5.220$, and the linear $R_{Z\gamma}$ becomes negative for $k>28/3$. The script marks those regions outside the model's physical domain, and a profile interval ending at a model edge has a domain-limited endpoint. A more precise nonnegative width parameterization would be needed to interpret the gap.

$$
\begin{aligned}
N_p(k)&=N_p^{\rm SM}R_p(k)\frac{R_{\gamma\gamma}(k)}{R_H(k)},\\
\nu_{ci}(k,\boldsymbol\theta)&=\frac{R_{\gamma\gamma}(k)}{R_H(k)}
\sum_p R_p(k)N_{p,ci}^{\rm SM}(\boldsymbol\theta)+B_{ci}(\boldsymbol\theta).
\end{aligned}
$$

Fit $k$ directly, profile nuisances, scan both signs in the validated domain, and check for competing minima and disconnected intervals. Resolve the process mixture of samples such as $ZH$ and $tH$ before applying mode-specific modifiers. Document the approximation that efficiencies and mass shapes are coupling independent, particularly for $tH$, whose kinematics can vary with the coupling. The yield dependence on interference and branching fractions requires a separate fit from $\mu_{t\bar tH}$.

### Uncertainties, significance, and sensitivity comparisons

Scan both parameters with profiled nuisances and report their best fits, approximate 68% intervals from $\Delta\mathrm{NLL}=0.5$, and approximate two-sided 95% intervals from $\Delta\mathrm{NLL}\simeq1.92$ where regular asymptotics apply. Report the measured $\sigma_{t\bar tH}\mathcal B_{\gamma\gamma}$, expected and observed discovery significance, and statistical-only and statistical-plus-systematic results. Use the one-sided discovery statistic $q_0=2[\mathrm{NLL}(0,\hat{\hat{\boldsymbol\theta}})-\mathrm{NLL}(\hat\mu,\hat{\boldsymbol\theta})]$ for a positive fitted signal and $q_0=0$ otherwise. Use $Z\simeq\sqrt{q_0}$ when its asymptotic calibration is valid. Test sparse-category behavior, interval coverage, and fit stability with Poisson pseudoexperiments where feasible.

Investigate luminosity, MC normalization and finite simulation statistics, photon energy scale and resolution, photon identification, jet energy scale, b-tagging, signal and background shapes, resonant background normalization, continuum functional form, and theoretical cross sections and branching fractions. Use documented sources and available variation samples, record nuisance correlations and constraint assumptions, and disclose unavailable variations or unquantified effects.

Compare the accessible inclusive diphoton baseline, targeted preselection, BDT-assisted selection, multiple score categories, full mass fit, and the effect of including systematics. Use consistent definitions of luminosity and mass windows, and report signal, continuum and resonant yields, efficiency and purity, expected significance, and expected signal-strength uncertainty. Explain the tradeoffs in each step and report the sensitivity supported by the course data.

## Layout and execution plan

~~~text
Physics_129/
├── README.md                 # analysis plan and reproduction commands
├── AGENTS.md                 # dated analysis and validation history
├── .gitignore
├── References/               # course materials and method sources
├── config/                   # frozen fit configuration and hashes
├── data/
│   ├── raw/                  # local ROOT downloads, excluded from the tar archive
│   ├── metadata/             # downloads, checksums, and ROOT inventory
│   └── processed/            # generated event, selection and feature tables (local only)
├── scripts/                  # full numbered pipeline and shared utilities
├── models/bdt_training/      # production classifier, scores and split
├── results/                  # stage-specific diagnostics, fits and validation studies
│   ├── tables/
│   ├── blinded_detector_fit/
│   ├── blinded_detector_coupling/
│   └── observed_fits/
└── report/                   # figures, tables, captions, and plotting inputs
~~~

References contains the original course materials. The pre-existing standalone HW3 directory is separate from the final project. Store unmodified ROOT files in data/raw, intermediate event records and scores in data/processed, and inventories, normalization information and provenance in data/metadata. Use config for validated settings, models for saved classifiers and their training metadata, results for stage-specific physics outputs, and report for figures, tables and their source notes. Numerical validation is documented in AGENTS.md and the corresponding results bundles.

Implement the analysis using Python scripts. The table gives the proposed execution order and outputs. Shared utilities may be introduced when logic is reused.

| Script | Planned work and outputs |
|---|---|
| 01_inspect_data.py | Inventory ROOT trees, branches, events and sample metadata |
| 02_process_events.py | Extract reconstructed objects, identifiers, weights, and event kinematics |
| 03_event_selection.py | Apply selections and produce process-level cutflow tables |
| 03b_select_photon_control.py | Materialize the disjoint photon-fail continuum control for BDT training |
| 04_feature_engineering.py | Compute a validated event-level feature table |
| 05_feature_analysis.py | Plot feature distributions, coverage and correlations |
| 06_train_bdt.py | Fit and optimize XGBoost feature configurations and save training metadata |
| 07_optimize_categories.py | Scan and assign two inclusive score categories, estimate yields, and validate tight-sideband counts and mass shapes |
| 08_mass_modeling.py | Fit category templates and produce mass plots and background-bias checks |
| 08b_validate_continuum.py | Check the peak extrapolation in disjoint photon controls and test transfer to the tight sidebands |
| 09_likelihood_analysis.py | Build the joint likelihood for both categories, validate on blinded Asimov data, and profile $\mu_{t\bar tH}$ |
| 10_coupling_analysis.py | Apply process-specific rate and diphoton branching-fraction modifiers, then fit and profile both signs of $\kappa_t$ |
| 11_systematic_analysis.py | Evaluate available systematic variations and pseudoexperiments, and compare statistical-only and systematic-inclusive fits |
| 12_summary_results.py | Generate report tables, figures, and numerical results from the validated analysis outputs |

`event_selection_common.py` is the shared module imported by scripts 03 and 03b. It provides the common object and kinematic cuts, diphoton reconstruction, cutflow bookkeeping, and selected-Parquet writer.

### Run the ROOT inventory locally

From Windows Command Prompt, use a Python environment with uproot and Awkward installed.

```cmd
cd /d "C:\Users\Gabriel\Physics_129"
python scripts\01_inspect_data.py
```

The inspector checks manifest file sizes, lists ROOT objects and branch types, records entry counts and candidate normalization fields, and samples up to five entries per file. It writes `data/metadata/root_inventory.json` and three tables under `results/tables/` (`root_file_inventory.csv`, `root_branch_coverage.csv`, and `root_feature_coverage.csv`). The feature table checks candidate branch names for all 25 proposed features by sample group. Use the full inventory and course documentation to confirm candidate mappings, selection definitions, and normalization conventions. Add `--sample-entries 0` for a metadata-only pass.

### Extract events locally

The extractor uses uproot, Awkward, NumPy, and PyArrow. Run a bounded preview from the project root in Command Prompt.

```cmd
python scripts\02_process_events.py --match data15_periodD --match _mc_346189. --max-entries-per-file 128
```

Run `python scripts\02_process_events.py` for the full manifest. The default output is `data/processed/events_preview/` for a subset and `data/processed/events/` for a full run. To keep multiple runs, provide a new `--output-dir` for each. Each directory contains one Parquet file per ROOT source and `run_summary.json` with source records, counts, repeated event-key totals, and signed weight summaries. The extractor audits data keys by run and event, and MC keys by DSID, run, and event. Source file and source entry uniquely locate every output row.

The stored leading-pair mass and transverse momentum use the two highest-`pT` stored photons before quality and acceptance cuts. Compute the selected pair and its mass in the selection stage. The extractor saves detector scale factors as inputs for later selection and yield corrections. Collision events have a unit base weight. Nominal MC base weights are signed and use the catalog normalization at 36.1 fb⁻¹ by default. The documented extra diphoton branching fraction is applied for alternative DSIDs 500554, 500555, and 506813. Other alternative samples keep all raw normalization fields and a null base weight pending review. Preview sums apply to the entries written.

Recommended dependencies when implementation begins are uproot, awkward, vector, NumPy, pandas, Matplotlib, SciPy, scikit-learn, XGBoost, and iminuit. Record versions, sample IDs and checksums, configurations and seeds, split assignments, cut and feature definitions, model settings, and exact commands with results. Use documented functions, project-relative paths, explicit inputs and outputs, and shared physics and normalization logic. Validate unit conversions, invariant masses, weight normalization, event uniqueness, train/validation/test disjointness, cutflows, bin expectations, and fit recovery. Exclude raw data from the submission tar independently of version-control settings.

### Run the event selection locally

From the project root in Windows Command Prompt, preview the selection on one collision period and nominal ttH.

```cmd
python scripts\03_event_selection.py --match data16_periodD --match _mc_346189. --max-entries-per-file 8192
```

The script reads the extractor's Parquet files for collision data and nominal MC. It writes selected Parquet files, `cutflow.csv`, `btag_70_benchmark.csv`, and `selection_summary.json`. The cutflow gives counts, signed base-weight sums, sums of squared weights, and separate trigP pass counts and weight sums. Selected events carry the recomputed diphoton mass, selected-object indices, channel, and original provenance. Both the analysis and the benchmark use the course's 70% working point. The analysis applies it to selected jets alongside the other physics requirements. The benchmark applies it to the stored jets before any event cuts.

The provisional lepton definition uses tight ID and isolation above 10 GeV, with the fiducial acceptance applied by lepton type. Jets use the stored small-R collections above 20 GeV and within |η| < 2.5. Additional JVT and overlap requirements remain subject to release-specific confirmation. The trigger flag stays diagnostic and detector scale factors remain separate from the signed base weights.

Preview output goes to `data/processed/selected_events_preview/`. For the full collision and nominal MC run, omit the match and entry-limit options. That run defaults to `data/processed/selected_events/`. Use a new `--output-dir` to keep multiple runs.

### Select the photon control in WSL

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/03b_select_photon_control.py --match data16_periodD --match data16_periodL --max-entries-per-file 128000
```

Run `python3 scripts/03b_select_photon_control.py` for the full collision inputs. The script reads `data/processed/events/` and checks all tight collision event keys from `data/processed/selected_events/`. It uses the common script 03 kinematic and top selection, ranks accepted photons before requiring exactly one tight-isolated photon and two loose-ID photons in the leading pair, and vetoes a second tight-isolated photon anywhere among the accepted photons. It selects the [105, 120) and [130, 160) GeV sidebands after the shared mass cut. The original photon flags and provenance are preserved.

Output uses the stage 03 schema, with the process value `continuum_control`, and includes a cutflow and overlap summary. Preview output defaults to `data/processed/photon_control_events_preview/`. Full output defaults to `data/processed/photon_control_events/`, where the audit benchmark is 6,539 selected events. Generate full control features with `python3 scripts/04_feature_engineering.py --input-dir data/processed/photon_control_events --output-dir data/processed/photon_control_features`.

### Run feature engineering in WSL

Use a WSL Python environment with NumPy and PyArrow. The bounded preview reads up to 128 selected events per matching file.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/04_feature_engineering.py --match data16_periodL --match _mc_346189. --match _mc_343981. --max-entries-per-file 128
```

For the full run, use `python3 scripts/04_feature_engineering.py` from the same directory. The default input is `data/processed/selected_events/`. The default output is `data/processed/features_preview/` for a subset and `data/processed/features/` for a full run. Each output contains `features.parquet`, `feature_coverage.csv`, and `feature_summary.json`. The summary records the BDT feature allowlist separately from provenance, identifiers, selection channel, diphoton mass, trigger, and weight metadata. Undefined feature values are floating-point NaNs. Mathematically defined zeros are retained.

### Run feature diagnostics in WSL

Use a WSL Python environment with NumPy, PyArrow, and Matplotlib. A bounded diagnostics run reads up to 128 feature rows per matching source.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/05_feature_analysis.py --match data16_periodL --match _mc_346189. --match _mc_343981. --max-entries-per-file 128
```

Run `python3 scripts/05_feature_analysis.py` for the full feature table. The preview writes to `results/feature_analysis_preview/` and the full run writes to `results/feature_analysis/`. Each run saves PNG figures, coverage and yield tables, histogram bin contents, feature and mass correlation tables, mass profiles, and `analysis_summary.json`. Use `--output-dir` to keep multiple runs.

Feature histograms use shared bin edges, signed base weights, and per-bin statistical errors of `sqrt(sumw2)`. Pairwise Pearson correlations use unweighted finite rows and report the pair count. Mass profiles report unweighted medians and 16th–84th percentiles. Mass-dependent collision checks use the 105–120 and 130–160 GeV sidebands, excluding the interval [120, 130) GeV. MC uses the full mass window, with separate mass-correlation rows for both sidebands. The 120 and 130 GeV boundaries can be specified with `--blind-window LOW HIGH`. Profile points and correlations require at least five finite entries or pairs, and correlations also require variation in both inputs.

### Train the BDT in WSL

Use a WSL Python environment with NumPy, PyArrow, SciPy, scikit-learn, Matplotlib, and XGBoost 2.1 or later. Run the full analysis from the project root.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/06_train_bdt.py
```

For a bounded preview, use `python3 scripts/06_train_bdt.py --max-events-per-stratum 96 --jobs 2`. Script 06 reads `data/processed/features/` and `data/processed/photon_control_features/`. The run bundle defaults to `models/bdt_training/` or `models/bdt_training_preview/`. Use `--output-dir` to save a new run alongside an existing one.

The script fits A, B, C, and C without the three diphoton-mass-normalized inputs. It saves each model at its best early-stopping iteration, one shared split in `split_assignments.parquet`, and model scores with process labels, provenance, and signed `weight_base` in `event_scores.parquet`. The model summary records feature order, software versions, and split counts. Classification metrics and validation ROC curves compare the feature sets. Minimum class-balanced validation log loss picks a reference for reporting held-out classification metrics and the tight-sideband transfer check. The final score categorization is a later analysis step.

Mass diagnostics include score quantiles in 5 GeV mass bins, Spearman correlations within each sideband and across both, and score-cut acceptance with binomial intervals. Score thresholds come from the 50th, 80th, and 90th score percentiles of the validation control. All candidates are checked on validation control events. The reference is also checked on held-out control events and tight collision sidebands. Tight collision scores in the [120, 130) GeV window are withheld at this stage. The script reports diagnostic cuts for checking the mass shape.

### Optimize score categories in WSL

Use the script 06 Python environment and the full BDT training bundle.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/07_optimize_categories.py
```

The default input is `models/bdt_training/` and the default output is `results/category_optimization/`. To use a newly generated bounded training bundle, pass `--bdt-dir models/bdt_training_preview --min-sideband-events 4`. That run uses `results/category_optimization_preview/` and its results are for workflow checks. Use `--output-dir` for another run.

For C and the C variant without the mass-normalized inputs, script 07 tests one category boundary at every distinct validation-control score. Scores at or above the boundary enter the high-score category. The remaining events enter the low-score category. The scan ranks eligible boundaries by the sum of the two categories' squared known-background Asimov counting significances in [120, 130) GeV. It scales the signed validation ttH yields by the inverse split fraction in each channel and uses signed nominal other-Higgs yields. The continuum estimate fits a common exponential to the pooled tight-sideband count ratio and allocates the expected continuum yield using validation-control acceptance in each sideband. By default, eligibility requires at least 20 expected events in each sideband of each category. The sensitivity calculation is a counting approximation for comparing cuts. The later category mass fit will profile the background and other uncertainties. [Cowan et al., Eq. 97](https://arxiv.org/abs/1007.1727)

After choosing the boundaries, script 07 compares the high-score fractions in 5 GeV mass bins from the held-out photon control and tight sidebands. It reports count support, Wilson intervals, score–mass Spearman correlations and a conditional binned comparison of the high- and low-score mass shapes. The selected cut stays fixed during these checks. The tight [120, 130) GeV data stay blinded. The output contains the cut scan and signed yield tables, sideband diagnostics and figures, a summary with both thresholds, and event assignments for validation and test samples, nominal resonant-background MC, and tight sidebands.

### Build the blinded mass model in WSL

Use the script 06 Python environment with the full script 07 outputs.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/08_mass_modeling.py
```

Script 08 reads `results/category_optimization/` by default and writes a new directory at `results/mass_modeling/`. Use `--output-dir` for another run. It uses the saved BDT C cut and applies the tight-data sideband filter at input. The exported observed counts are blank for [120, 130) GeV. The default bins are 5 GeV wide in the sidebands and 1 GeV wide in the blinded window. Both widths can be varied with `--sideband-bin-width` and `--peak-bin-width`.

For each score category the script fits one continuum exponential jointly to the two sidebands with a binned Poisson likelihood and fixed nominal Higgs tails. The power law provides a second smooth extrapolation. The uncertainty quoted for each continuum peak yield is propagated from the sideband fit covariance. The comparison at zero SM ttH yield in the sideband fit measures sensitivity to the assumed signal leakage.

The signal Gaussian uses held-out signed ttH weights scaled by the inverse test fraction in each channel. The validation sample supplies an independent shape comparison. The Gaussian core is fitted to signed bin sums with their squared-weight variances, and the final template integrates to the signed full-range yield. Other Higgs production modes share a fitted mass shape within each category and retain their individual signed nominal normalizations. The template tables record the original MC bin sums and squared-weight sums as well as the smooth yields. The comparison of MC and fitted sideband integrals tracks the Gaussian tail approximation.

The low-score bias study compares an exponential, a power law, and an exponential with a quadratic term in its exponent. Each continuum is fitted to the same tight sidebands, then supplies simulated spectra across the full fit range. The script fits every truth spectrum with each candidate shape and a signed ttH yield, using both zero and nominal SM ttH injections. It runs an Asimov check and 250 Poisson spectra per truth shape and injection by default. The SM signal is added independently to the same background draws used for the zero-signal study, and each fit shape sees those same samples. Use `--bias-toys 0` for Asimov checks alone or `--bias-seed` to change the toy seed.

`continuum_shape_comparison.csv` records sideband fit quality and the extrapolated continuum under the peak. `continuum_bias_tests.csv` gives fitted minus injected yield in events and as a fraction of the local Poisson statistical error after profiling continuum normalization and shape. It reports toy spread, the Monte Carlo error of the toy mean bias, and the paired response to the SM signal injection. The denominator for both relative bias columns is the Asimov fit's statistical error. The high-score exponential and power-law Asimov checks are unchanged in scope. The study tests analytic alternatives, and a full-range continuum control or simulation is still needed for an empirical check across the peak. [ATLAS background validation](https://arxiv.org/pdf/2207.00348#page=23)

The main outputs also include `mass_model_summary.json`, `mass_model_bins.csv`, `higgs_templates.csv`, and the mass-model and MC-template figures for both categories. To save the study alongside an existing mass model, run `python3 scripts/08_mass_modeling.py --output-dir results/mass_modeling_bias_check`.

### Validate the continuum in disjoint full-mass controls

Run in WSL from the project root using the existing selection, feature, BDT and fitting dependencies.

```bash
python3 scripts/03b_select_photon_control.py --full-mass-control --batch-size 150000
python3 scripts/04_feature_engineering.py --input-dir data/processed/photon_control_full_mass_events --output-dir data/processed/photon_control_full_mass_features
python3 scripts/08b_validate_continuum.py
```

The optional full-mass selection admits 120–130 GeV only in the disjoint photon control. Script 03b compares event identities with the tight selection and never requests tight mass values. Script 08b checks that the original control sideband identities and saved BDT scores are reproduced. It fits only the held-out sideband test partition, accounts for its sampling fraction, and predicts the full control yield and mass distribution in 120–130 GeV. The frozen BDT C, full-precision category boundary, binning and continuum families match the likelihood. Script 09's blinded-input guard checks that the tight peak cells are empty.

An independent check uses a second control with two loose-ID photons and zero tight-isolated photons in the accepted collection. None of these events contributed to fitting or tuning the BDT, so all of its sidebands are used.

```bash
python3 scripts/03b_select_photon_control.py --full-mass-control --zero-tight-control --batch-size 150000
python3 scripts/04_feature_engineering.py --input-dir data/processed/photon_double_fail_full_mass_events --output-dir data/processed/photon_double_fail_full_mass_features
python3 scripts/08b_validate_continuum.py --control-features data/processed/photon_double_fail_full_mass_features --output-dir results/continuum_extrapolation/zero_tight
```

The study checks proportional control-to-tight transfer in the tight sidebands and predicts the two sideband bins adjacent to the window from fits with those bins withheld. It compares the control peak yield and shape to the prediction with 1,000 Poisson toys per category. Each toy fluctuates the control observations and refits the control sidebands. To check the size of a Higgs-like bias, it transports the measured binwise control residual to a synthetic tight peak and fits a signed ttH template with the continuum profiled. The quoted uncertainty of that proxy is the spread from control statistics at fixed tight continuum. Its interpretation is conditional on smooth control-to-tight transfer. Outputs include a JSON summary, a mass-bin CSV with blank tight peak entries, and a closure figure. The checks do not change the tight likelihood.

The full run selected 8,280 one-tight and 24,925 zero-tight events, with 1,741 and 4,976 in their respective 120–130 GeV windows. The two controls and the tight selection have pairwise disjoint collision event identities. The peak yield tests gave toy p-values of 0.133 and 0.708 for the one-tight low- and high-score categories, and 0.540 and 0.998 for the zero-tight categories. The zero-tight low-score shape test gave p = 0.021. Its transported signal-like residual was −0.34 ± 3.08 events. The one-tight low-score proxy was +11.40 ± 7.56 events. These uncertainties describe control counting and the control sideband fit. Nominal signed Higgs MC gives 3.84 and 2.63 in-window events in the one-tight classifications and 0.62 and 0.46 in the zero-tight classifications, compared with observed control counts of 1,644/97 and 4,770/206. The empirical fits use uncorrected control counts.

The blinded sensitivity comparison in `results/continuum_extrapolation/blinded_continuum_sensitivity.json` uses script 11's SM Asimov likelihood. For each control in turn, the diagnostic replaces the widths of the two analytic bias constraints with the quadrature sum of each measured signed proxy and its toy spread. The expected significance is 1.338 with the analytic bias constraints, 1.255 with the zero-tight stress widths, and 1.140 with the one-tight stress widths. The adopted widths in script 11 round the one-tight scales upward.

### Run the joint blinded likelihood in WSL

Use the same WSL Python environment and the script 08 bias-check bundle.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/09_likelihood_analysis.py
```

Script 09 checks that the observed peak cells in the input are blank and constructs full expected spectra from the sideband-fit continua and the nominal Higgs templates. Both BDT C categories share a nonnegative `mu` for ttH. The model profiles an exponential of a quadratic in the low-score category and a simple exponential in the high-score category. Each category has independent continuum parameters. Nominal Higgs template yields and shapes are fixed for this statistics-only study. The quoted sensitivity is conditional on the chosen continuum families.

The script validates recovery of `mu=0` and `mu=1` on Asimov spectra. It reports the median expected discovery significance from `q0`, approximate 68% and 95% profile intervals for `mu=1`, and the asymptotic median expected 95% CLs upper limit on `mu` under background only. It runs 1,000 Poisson pseudoexperiments per injection by default and compares the median signal-injected `q0` with the background-only toy distribution. Use `--toys-per-hypothesis 0` for the Asimov calculations alone or `--seed` to change the toys. [Asimov and profile-likelihood methods](https://arxiv.org/pdf/1007.1727#page=20)

The default output is `results/likelihood_analysis/`, with `likelihood_summary.json`, `asimov_mass_bins.csv`, `profile_scan.csv`, `signal_strength_profile.png`, and the optional `poisson_tests.csv`. Use `--output-dir` to keep another run. This stage uses no tight collision observations in [120, 130) GeV.

### Run the blinded coupling profile in WSL

Use the script 09 environment and its expected-only output bundle.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/10_coupling_analysis.py
```

Script 10 checks the nine nominal production modes against the download manifest. It reproduces the script 09 SM Asimov expectations bin by bin and profiles its two-category likelihood at each coupling point using the rescaled Higgs templates. Each mode is multiplied by its production cross-section ratio and the common diphoton branching-fraction ratio. This preserves the nominal signed yields at $\kappa_t=1$ and keeps the nominal acceptance and mass shape of each mode fixed. The observed peak remains blinded.

The default range is `[-10, 10]` with a maximum grid spacing of 0.025. The scan identifies disconnected physical and confidence intervals, marking roots of the rounded width expressions separately from likelihood crossings. The outputs in `results/coupling_analysis/` are `coupling_summary.json`, `coupling_profile.csv`, and `coupling_profile.png`. The 68% and 95% expected sets use asymptotic profile-likelihood thresholds and count statistical variation with profiled continua. Use `--output-dir` to preserve another run or `--likelihood-dir` to supply a different blinded script 09 result. [Resolved coupling ratios](https://escholarship.org/content/qt3gg8t9xw/qt3gg8t9xw.pdf?v=lg#page=41)

### Run the blinded systematic study in WSL

Use the script 09 Python environment and the matching blinded outputs from scripts 08–10.

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/11_systematic_analysis.py
```

The script fits the same Standard Model Asimov spectrum twice. The statistical-only fit profiles the continuum normalization and shape in each BDT C category. The systematic-inclusive fit adds the supported nuisance parameters to that likelihood. The script validates the blinded input bundles and checks that the nominal prediction reproduces the SM spectrum in every bin. It has no unblinding mode.

The rate constraints use a 3.2% luminosity uncertainty, a 3.08% diphoton branching-fraction uncertainty, and symmetrized inclusive Higgs production-rate uncertainties. The rate response is log-normal with Gaussian constraints. Luminosity and diphoton branching fraction are common to all Higgs modes and both categories. Each production rate is correlated across categories, with shared priors for the two WH charges and for the two single-top Higgs processes. The individual inclusive inputs represent rates at the SM point and are applied as fixed fractional uncertainties over the coupling scan. [Luminosity](https://arxiv.org/pdf/1802.04146#page=24) · [Branching fraction](https://arxiv.org/pdf/1802.04146#page=4) · [Inclusive production rates](https://cds.cern.ch/record/2894897/files/ANA-HIGG-2023-11-PAPER.pdf#page=5)

Finite-MC yield effects are constrained separately by category and mode using the ratio of the square root of the sum of squared event weights to the signed yield. For the ttH mass shape, one nuisance per category varies the Gaussian mean and width together by the difference between the held-out and validation fits, preserving the integral. Each category has an independent, zero-centered Gaussian constraint on the signed, ttH-shaped continuum term. The adopted standard deviations are 14 events in low score and 1.75 events in high score. They round the one-tight control's diagnostic scales of 13.68 and 1.724 events upward. Each scale combines the transported residual and its counting spread in quadrature. The one-tight category is closer to the tight photon selection, and these widths also cover the smaller zero-tight scales. Use `--continuum-bias analytic` to reproduce comparisons based on the earlier background-only Asimov biases.

The output bundle includes the interval and significance summary, both profile scans, the profile figure, the full nuisance input table, and a local Fisher error comparison with each uncertainty group added separately. The profile intervals use asymptotic likelihood thresholds. The coupling result remains conditional on the rounded width formulas and fixed per-mode acceptances. The default maximum Asimov coupling grid spacing is 0.05.

The default run generates 500 Poisson pseudoexperiments per injection at $\mu_{t\bar tH}=0,1$ and $\kappa_t=+1,-1$. The two SM injections share the same simulated counts and auxiliary measurements. The true continuum and systematic parameters are fixed at their nominal values, with independent Gaussian auxiliary measurements drawn around the true nuisance values per toy. The fit profiles the continuum and all 31 constrained parameters using those auxiliaries. Each toy checks whether the injected value is in the likelihood set by comparing its profiled statistic to the global minimum, scanning both coupling signs and every valid model segment. It uses the same cutoffs as the Asimov profiles, 1 and approximately 3.84. This estimates pointwise coverage under the nominal model. Coverage at other nuisance or coupling truths requires additional tests.

The default toy bundle is `results/systematic_analysis_control_bias_coverage/`, with `poisson_coverage.csv` reporting counts, coverage and 95% Wilson Monte Carlo intervals, and `poisson_toy_fits.csv` reporting the best fit and test statistic at the injection. Use `--toys-per-injection 0` for the Asimov-only run, which writes to `results/systematic_analysis_control_bias/`. Use `--seed` for an independent ensemble, `--toy-kappa-step` to refine the grid that seeds each toy's coupling minima, and `--jobs` to use multiple worker processes if cores are available. The default `--seed` is `12911`. Use `--output-dir` to preserve another run. All mass counts used as toy observations are simulated, and the observed peak stays blinded.

With the earlier analytic bias constraints, the 68% profile set at $\kappa_t=-1$ covered 60.4% of the toys, with a 95% Monte Carlo interval of 56.1–64.6%. The 95% set covered 94.2%. At the $\mu_{t\bar tH}=0$ boundary the 68% and 95% sets covered 84.8% and 98.4%. Those coverage checks used the asymptotic cutoffs. The adopted control-bias Asimov run gives an expected significance of 1.136 sigma and an expected 68% $\mu_{t\bar tH}$ interval of [0.112, 2.047].

### Calibrate the blinded coupling thresholds in WSL

```bash
cd /mnt/c/Users/Gabriel/Physics_129
python3 scripts/11_systematic_analysis.py --calibrate-kappa
```

Script 11 generates Poisson spectra and Gaussian auxiliary measurements at nominal nuisance truth. It fits each toy at its injected coupling and with the coupling free, profiling all 31 constrained nuisance parameters and the two continua. The free fit starts in each region of the nominal Higgs yield curve across both signs and all valid model segments. For confidence level $p$, the critical value at each of the 19 calibration points is the sorted toy statistic at rank $\lceil(n+1)p\rceil$. The calculation linearly interpolates the thresholds within each physical segment, including its endpoints, and checks pointwise coverage with separate simulations at 13 points. These include calibration points and intermediate points. Calibration and validation use independent random streams.

The expected sets are obtained by intersecting the SM Asimov profile with the interpolated thresholds and returning every accepted interval. Reported model edges come from the rounded coupling model. The validation measures coverage at the tested points conditional on the model and nominal nuisance truth. It does not establish uniform coverage over all coupling and nuisance values. This calibration applies to the coupling profile. The signal-strength profiles retain their existing thresholds.

The default output is `results/systematic_analysis_control_bias_kappa_calibration/`. It contains `kappa_calibrated_thresholds.csv`, `kappa_calibrated_coverage.csv` with 95% Wilson Monte Carlo intervals, `kappa_calibration_toys.csv` with both ensembles, and the expected sets in `systematic_summary.json`. Defaults are 240 toys per calibration point and 240 independent toys per validation point. Use `--calibration-toys`, `--calibration-validation-toys`, or `--jobs` to change those settings. The ordinary Poisson study is skipped by default in this mode. Tight observed events in the signal window stay blinded.

The historical calibration in `results/systematic_analysis_kappa_calibration/` uses the analytic bias widths and the rounded coupling model. At $\kappa_t=-1$, its 68% and 95% sets covered 67.5% and 92.5% of independent toys. Its expected 68% sets are `[-0.8022, -0.2175]`, `[0.4608, 3.7962]`, and `[5.6769, 6.6412]`. Its 95% sets are `[-0.9558, 4.2984]` and `[5.2202, 6.9812]`. Recalibrate after settling the detector and coupling model with the adopted control-based widths.

The blinded follow-up under `results/systematic_analysis_control_bias/` audits both jet-resolution variation arrays in all nine nominal MC files. It also tests the Appendix B Table 14 decay-width coefficients with the existing production rates and efficiencies. The candidate removes both partial-width domain gaps on the scan and gives one expected asymptotic 95% set of [−1.010, 6.777]. The candidate is a diagnostic pending a decision on coupling-dependent acceptance and a fresh toy calibration. [ATLAS width parameterizations](https://pure-oai.bham.ac.uk/ws/portalfiles/portal/203751697/ATLAS2023MeasurementProperties.pdf#page=61)

### Replay the released jet-resolution variations

Run `python3 scripts/11b_jet_resolution.py` from the WSL project root. The script joins nominal simulation Parquet rows to the original ROOT entries and checks identifiers and jet momenta. It reruns the selection and frozen BDT C for the nominal jets and for each released JER effective nuisance parameter's up variation. It scales jet energy by the shifted-to-nominal jet momentum ratio at fixed angles. The skim supplies neither varied MET nor jets excluded before ntuple writing, so the replay uses nominal MET and varies the stored jet collection. It checks the nominal selection and saved MC scores. The output in `results/jet_resolution/` contains signed category yield shifts, paired MC counting errors, migration tables including rejected events, and a separate b-tag weight comparison. The study uses simulation only.

For the nominal 70% selection (`jet_btag_quantile >= 4`), use `ScaleFactor_BTAG` once if applying a tagging correction. The 2025 writer multiplies DL1dv01 continuous per-jet scale factors over its stored jets for this branch. In the nominal selected sample every stored jet is retained. `ScaleFactor_FTAG` comes from the EventInfo decoration and overlaps the same correction. Neither is a separate 70% fixed-cut branch. The JER replay uses the current signed base weights, and the b-tag comparison shows the candidate nominal reweighting without changing fit inputs. [Jet production source](https://gitlab.cern.ch/atlas-outreach-data-tools/physlitetoopendata/-/blob/2025beta/Root/JetInfo.cxx#L95) · [Event production source](https://gitlab.cern.ch/atlas-outreach-data-tools/physlitetoopendata/-/blob/2025beta/Root/PhysLiteToOpenData.cxx#L235) · [Working-point mapping](https://indico.cern.ch/event/1564767/contributions/6734165/attachments/3179598/5655703/Intro%20to%20the%20O%26E%20Open%20Data.pdf#page=8)

### Run the blinded detector-updated signal-strength fit

Run `python3 scripts/11c_detector_fit.py` from the WSL project root with the selection, feature, BDT and fit dependencies. This rebuilds the nominal Higgs templates from signed base weights multiplied by one tagging factor, including the original signal test and validation split factors. It uses `ScaleFactor_BTAG` whenever positive. For a negative product it checks that `ScaleFactor_FTAG` is positive and equals the magnitude of `ScaleFactor_BTAG` within floating-point precision, then uses that positive value once. This preserves the signs of generator weights. It refits the continua to the same blinded tight sidebands. The stored nominal simulation weights and earlier fit outputs remain available.

The full nominal and shifted MC replays use the same event-level tagging factor. For each JER component, the varied-to-nominal signed yield ratio defines the up response for each production mode and BDT category. The fit uses one Gaussian nuisance per component, shared across processes and categories, with a log-normal interpolation and reciprocal down response because the release provides only the up shifts. It keeps the rebuilt nominal diphoton shapes and MET. This models JER-driven migrations through yields and assumes negligible shifts in the selected diphoton mass shape within a category.

The output `results/blinded_detector_fit/` contains the rebuilt mass model, JER responses and paired MC errors, nuisance inputs, expected signal-strength profiles and fit summary. This stage runs the SM Asimov signal-strength fit and does not run a coupling scan or use tight signal-window counts.

### Fit the detector-updated coupling model while blinded

Run `python3 scripts/11d_detector_coupling.py` in WSL after the detector-updated signal-strength fit. This uses the rebuilt b-tag-weighted templates and the two JER responses from `results/blinded_detector_fit/`. It keeps the existing production modifiers and replaces the three loop-induced decay-width ratios by the ATLAS Appendix B Table 14 expressions with all couplings except the top Yukawa fixed. Each partial width is normalized to its SM value. The total width uses the three Table 14 SM fractions, with a constant contribution for the fixed channels. [ATLAS width parameterizations](https://pure-oai.bham.ac.uk/ws/portalfiles/portal/203751697/ATLAS2023MeasurementProperties.pdf#page=61)

The nominal model uses fixed acceptance per mode and category. The inventory contains nominal single-top Higgs samples and a different-generator/shower tHjb sample, without identified matched coupling variations or dedicated reweights. The blinded diagnostic varies the selected tHjb and tWH rates by up to 14% and 20%, respectively, using the variation sizes from the ATLAS Run 1 analysis as external stress benchmarks. It anchors the variation at zero at the SM point and tests coherent and opposing category shifts. These tests quantify sensitivity to plausible changes without claiming an acceptance measurement or uncertainty bound for the course selection. [ATLAS Run 1 acceptance study](https://cds.cern.ch/record/1754508/files/ATLAS-HIGG-2013-25.pdf#page=9)

The output `results/blinded_detector_coupling/` includes the expected profiles, pointwise critical values and independent coverage checks at nominal nuisance truth. The default uses 240 independent Poisson pseudoexperiments at each of 20 calibration points and 15 validation points, with Gaussian auxiliary fluctuations for all 33 nuisances. Additional points around the diphoton-width minimum probe the transition between the positive-coupling solutions. If an unconstrained optimization returns a nonpositive bin expectation, the fit repeats with an explicit positivity constraint, which also handles empty toy bins. The calibration is for the nominal fixed-acceptance fit. The tight mass bins in the signal window remain blinded.

The published detector-updated run gives expected calibrated 68% intervals of `[-0.8133, -0.2094]`, `[0.3965, 3.9881]`, and `[5.3733, 6.4272]` and a 95% interval of `[-0.9995, 6.7412]`. At each of \(\kappa_t=\pm1\), the 68% coverage is 67.9%. The pointwise validation found undercoverage at −0.55 and 0.7 for the nominal 68% set and at 6.75 for the nominal 95% set. The asymptotic 95% endpoints moved by at most 0.016 under the acceptance benchmarks.

### Frozen inputs and synthetic observed-fit dry run

The model, selection, frozen BDT, category boundary, detector templates and coupling toy thresholds are recorded and fingerprinted in `config/observed_fit_freeze.json`. The manifest records fixed single-top Higgs acceptances, the observed procedure's interval rules, and the limitations of the pointwise coupling calibration. The observed-fit core accepts one shared array of integer bin counts in low-score then high-score order. It profiles all 33 nuisance parameters. The rate fit uses the nonnegative signal-strength domain and reports the asymptotic discovery statistic. The coupling fit scans both signs and inverts the frozen pointwise thresholds.

To repeat the synthetic test in WSL, run `python3 scripts/12_observed_fits.py --synthetic-only --output-dir results/observed_fit_dry_run_repeat`. Add `--freeze` only when creating a new manifest. The runner requires synthetic mode and rejects changes to the manifest inputs. The published dry run uses one SM Poisson draw with seed 12913 and nominal auxiliary values for both fits. It stores the common 38-bin spectrum, the profiles and a synthetic-labeled summary in `results/observed_fit_dry_run/`. A separately authorized spectrum builder is required for real tight counts.

### Authorized real-data fit

After explicit authorization for the real window, run `python3 scripts/12b_unblind_collision.py --unblind-tight-peak` in WSL. The runner checks the freeze manifest before reading real peak counts. It matches peak features and masses against the archived tight selection, scores the authorized collision events with frozen BDT C, and fills the peak bins in the same two spectra passed to both fits. The sideband counts are taken from the frozen mass-model bundle. Outputs in `results/observed_fits/` include the shared collision spectra, profile scans and summary. The synthetic dry run and blinded inputs remain available.

The authorized run used 884/51 tight sideband events and 187/18 tight peak events in the low/high categories. The observed signal strength was 1.378, with 68% and 95% profile intervals of [0.488, 2.428] and [0, 3.637]. The one-sided asymptotic local significance was 1.610 sigma with p = 0.0537. The observed best-fit coupling was 6.046, with calibrated 68% sets of [−0.846, −0.344], [0.625, 3.786], and [5.525, 6.480] and a 95% set of [−1.017, 6.783]. The coupling fit includes the Standard Model point in its 68% set. Report the fixed single-top Higgs acceptance and pointwise coverage limitations with these results.

## Open decisions before implementation

- Confirm the detector correction conventions and alternate-sample definitions before using corrected yields or alternate Higgs samples.
- Confirm the exact ROOT schema, feature feasibility, object definitions, b-tag working point mapping, and availability of variations. Resolve missing-object patterns and top-candidate resolutions from the available data and MC.
- Check the fitted BDT's continuum transfer in the tight sidebands. Fix thresholds, mass binning, continuum and resonant templates, and nuisance correlations using validation and simulation before unblinding.
- Validate the coupling domain, sample composition, and efficiency approximation before interpreting either sign of $\kappa_t$.


### Report assets

Generate the photon-only sensitivity baseline with `python3 scripts/13a_sensitivity_baseline.py` in WSL, then generate all seven report figures and six tables with `python3 scripts/13_report_artifacts.py` using the analysis environment with PyMuPDF installed. The baseline is already saved in `report/data/photon_baseline.json` and does not need to be rerun. The figure/table generator checks the frozen input hashes and observed likelihood, uses the saved score and profile artifacts, and writes vector PDF/PNG figures and CSV/LaTeX tables to `report/figures/` and `report/tables/`. Caption drafts and precise conventions are in `report/figure_table_notes.md`.

### Final artifacts and submission

The final fit inputs and observed results are in `config/observed_fit_freeze.json`, `results/blinded_detector_fit/`, `results/blinded_detector_coupling/`, and `results/observed_fits/`. The other result directories contain the supporting blinded tests and intermediate analysis choices. The production classifier and event-level split are in `models/bdt_training/`. The bounded preview model and Python bytecode caches have been removed as reproducible development artifacts.

The report manuscript is maintained separately in Overleaf. The submission archive `physics_129_final_project_artifacts.tar` includes scripts, references, sample metadata, saved models and their evaluation artifacts, frozen configuration, and result/report figures and tables. It excludes `data/raw/`, `data/processed/`, the reference homework ROOT sample, and the archive itself. The excluded event and feature tables can be regenerated using the documented workflow after downloading the raw data from the source URLs and checksums in `data/metadata/`.

