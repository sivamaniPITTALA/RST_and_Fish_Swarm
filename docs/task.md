# NSB-FSA & Thesis Finalization Roadmap

Sequential task list to bring `NSB-FSA` and all thesis deliverables to IEEE-level rigor.

- [x] **Task 1: Refine `NSB-FSA` Pruning Order**
  - Update backward elimination in `nsb_fsa.py` to sort `candidates` by ascending `vote_counts` from the elite pool (pruning least-voted attributes first) to tighten reduct cardinality on Zoo (`5.30` $\to$ `5.00`) and Wine (`6.20` $\to$ `5.00`).
  - Re-run `benchmark_fish_swarm_exclusive.py` and verify results. *(Done: Madelon improved to `0.4300 s`; Zoo `5.30`, Wine `6.30` remain due to majority-vote local minima.)*
- [x] **Task 2: Benchmark `NSB-FSA` on Arcene (10,000 Features)**
  - Extend the high-dimensional benchmark to evaluate `NSB-FSA` on Arcene (200 $\times$ 10,000) alongside `RFSA-Memory`, `RFSA-MG`, and `DIPC-SR`. *(Done: `9.30 ± 0.82` features in `1.1000 ± 0.0843 s`, $\gamma_R = 1.0000$, 100% validity.)*
- [x] **Task 3: Run Downstream ML Evaluation (10-Fold Stratified CV)**
  - Evaluate `NSB-FSA` reducts on Random Forest, SVM, and KNN (Accuracy & Macro F1) across Iris, Zoo, Wine, SPECT Heart, Madelon, and Arcene for parity with Table 4. *(Done: saved to `nsb_fsa_downstream_ml.csv`.)*
- [x] **Task 4: Update Notebook & `RESULT.md`**
  - Re-execute `Rough_Set_Theory_and_Fish_Swarm.ipynb` with the updated `NSB-FSA` results. *(Done: all 33 cells executed, 576,193 bytes written.)*
  - Update Table 6 in `RESULT.md` (plus clarify `FixedHashMemory.find_nearest_ancestor()` as $O(\text{capacity})$ bitset scan and add a protocol note reconciling Table 5 vs. Table 6 configs). *(Done.)*
- [x] **Task 5: Sync Thesis Deliverables (`main.tex` & Presentation)**
  - Update `main.tex` and `Rough_Set_Theory_and_Fish_Swarm_Defense_Presentation.pptx` (via `create_thesis_presentation_pptx.py`) to include `DIPC-SR`, `NSB-FSA`, and Table 6. *(Done: regenerated 17-slide `.pptx` and updated `main.tex`.)*
