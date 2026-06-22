# Preflight layer debug

**Preflight pass (structure): True**  (failures: 0)

## Labels & positives per layer

| layer | #labels | cold train_pos | cold trainable | cold test_pos | warm test_pos | cold base_rate | warm base_rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| common | 4684 | 24489616 | 4684 | 10246517 | 10855800 | 4.05e-02 | 4.29e-02 |
| mid | 1967 | 210052 | 1967 | 67199 | 83567 | 6.32e-04 | 7.86e-04 |
| rare | 4879 | 56075 | 4519 | 17794 | 21725 | 6.75e-05 | 8.24e-05 |
| serious_rare | 1195 | 13116 | 1098 | 4303 | 5301 | 6.66e-05 | 8.21e-05 |

## Split integrity / leakage

- unique pair_ids: **True** · duplicate unordered pairs: **0**
- cold: train/test pair overlap **0**, test-pairs-with-unseen-drug **1.0** (true drug-holdout: True)
- warm: train/test pair overlap **0**, test-pairs-with-unseen-drug **0.0009** (transductive: True)

## Integrity checks

- partition_covers_all_labels_once: **True**
- forward_shape_B_x_12725: **True**
- head_sizes_match_layer_index: **True**
- scatter_maps_heads_to_correct_columns: **True**
- serious_rare trainable fraction: **0.9188**

## Sample labels per layer (3 most + 3 least frequent)

### common
| meddra_id | name | train_freq | serious | n_pos(train) | test_pos(cold) |
|---|---|---:|:--:|---:|---:|
| 10028813 | Nausea | 93230 | False | 93230 | 41807 |
| 10013968 | Dyspnoea | 90162 | False | 90162 | 40487 |
| 10012735 | Diarrhoea | 88383 | False | 88383 | 39827 |
| 10023391 | Ketosis | 200 | False | 200 | 57 |
| 10056242 | Parkinsonian gait | 200 | False | 200 | 36 |
| 10061831 | Ear operation | 200 | False | 200 | 40 |

### mid
| meddra_id | name | train_freq | serious | n_pos(train) | test_pos(cold) |
|---|---|---:|:--:|---:|---:|
| 10005430 | Blood cholinesterase decreased | 199 | False | 199 | 91 |
| 10011013 | Corneal erosion | 199 | False | 199 | 63 |
| 10035732 | Pneumonia respiratory syncytial viral | 199 | True | 199 | 142 |
| 10000890 | Acute myelomonocytic leukaemia | 50 | True | 50 | 20 |
| 10003620 | Athetosis | 50 | False | 50 | 11 |
| 10004272 | Benign hydatidiform mole | 50 | False | 50 | 11 |

### rare
| meddra_id | name | train_freq | serious | n_pos(train) | test_pos(cold) |
|---|---|---:|:--:|---:|---:|
| 10011634 | Culture throat positive | 49 | False | 49 | 21 |
| 10019299 | Heart rate | 49 | False | 49 | 12 |
| 10021402 | Illogical thinking | 49 | False | 49 | 2 |
| 10000223 | Abortion induced complicated | 0 | False | 0 | 0 |
| 10000613 | ACTH-producing pituitary tumour | 0 | False | 0 | 1 |
| 10001534 | Air-borne transmission | 0 | False | 0 | 2 |

### serious_rare
| meddra_id | name | train_freq | serious | n_pos(train) | test_pos(cold) |
|---|---|---:|:--:|---:|---:|
| 10001326 | Adrenal carcinoma | 49 | True | 49 | 19 |
| 10008912 | Chronic hepatitis C | 49 | True | 49 | 24 |
| 10019053 | Hairy cell leukaemia | 49 | True | 49 | 19 |
| 10001329 | Adrenal cortex atrophy | 0 | True | 0 | 0 |
| 10001368 | Adrenal insufficiency neonatal | 0 | True | 0 | 2 |
| 10001416 | Adult T-cell lymphoma/leukaemia recurrent | 0 | True | 0 | 0 |
