# Edge AI Benchmark Suite for Accuracy-Efficiency Trade-offs

Generated at: `2026-04-10T22:36:01.109166+00:00`

## Benchmark Table

| dataset              | modality   | model_name          | family                  | primary_metric   |   accuracy |     f1 |   auroc |   latency_ms |   throughput_samples_s |   memory_mb |   model_size_mb |   params_m |   flops_g |   energy_proxy | notes                                                      |   composite_score |
|:---------------------|:-----------|:--------------------|:------------------------|:-----------------|-----------:|-------:|--------:|-------------:|-----------------------:|------------:|----------------:|-----------:|----------:|---------------:|:-----------------------------------------------------------|------------------:|
| CIFAR-10 Subset      | vision     | ConvNeXt-Tiny       | vision_backbone         | accuracy         |     0.94   | 0.9405 |  0.998  |      84.1274 |                 11.887 |    2362.02  |         111.343 |  27.82     |     4.455 |       198.71   | Frozen pretrained backbone with logistic regression probe. |          0.9595   |
| 20 Newsgroups Binary | text       | DistilBERT Encoder  | lightweight_transformer | auroc            |     0.9375 | 0.9389 |  0.991  |      84.1531 |                 11.883 |    2598.23  |         265.459 |  66.363    |   nan     |       218.649  | Frozen encoder with logistic regression head.              |          0.9558   |
| Synthetic Churn      | tabular    | XGBoost             | classical_ml            | auroc            |     0.928  | 0.9043 |  0.9818 |       0.1361 |               7348.19  |     492.401 |           0.402 |   0.007422 |   nan     |         0.067  |                                                            |          0.938033 |
| Synthetic Churn      | tabular    | Random Forest       | classical_ml            | auroc            |     0.914  | 0.8847 |  0.9778 |       3.1458 |                317.886 |     485.695 |           4.376 |   0.05377  |   nan     |         1.5279 |                                                            |          0.9255   |
| CIFAR-10 Subset      | vision     | EfficientNet-B0     | vision_backbone         | accuracy         |     0.89   | 0.8908 |  0.9926 |      31.2519 |                 31.998 |    1828.13  |          16.133 |   4.008    |     0.385 |        57.1326 | Frozen pretrained backbone with logistic regression probe. |          0.924467 |
| CIFAR-10 Subset      | vision     | MobileNetV3         | vision_backbone         | accuracy         |     0.86   | 0.8599 |  0.9871 |      18.8294 |                 53.109 |    1429.85  |          16.911 |   4.202    |     0.215 |        26.9232 | Frozen pretrained backbone with logistic regression probe. |          0.902333 |
| CIFAR-10 Subset      | vision     | ResNet18            | vision_backbone         | accuracy         |     0.84   | 0.8395 |  0.9869 |      39.1655 |                 25.533 |     855.216 |          44.748 |  11.177    |     1.824 |        33.495  | Frozen pretrained backbone with logistic regression probe. |          0.8888   |
| Synthetic Churn      | tabular    | Logistic Regression | classical_ml            | auroc            |     0.822  | 0.7535 |  0.8897 |       0.0606 |              16493.6   |     474.436 |           0.002 |   1.3e-05  |   nan     |         0.0288 |                                                            |          0.821733 |

## Pareto Front

| dataset         | modality   | model_name          | family          | primary_metric   |   accuracy |     f1 |   auroc |   latency_ms |   throughput_samples_s |   memory_mb |   model_size_mb |   params_m |   flops_g |   energy_proxy | notes                                                      |   composite_score | is_pareto   |
|:----------------|:-----------|:--------------------|:----------------|:-----------------|-----------:|-------:|--------:|-------------:|-----------------------:|------------:|----------------:|-----------:|----------:|---------------:|:-----------------------------------------------------------|------------------:|:------------|
| Synthetic Churn | tabular    | Logistic Regression | classical_ml    | auroc            |      0.822 | 0.7535 |  0.8897 |       0.0606 |              16493.6   |     474.436 |           0.002 |   1.3e-05  |   nan     |         0.0288 |                                                            |          0.821733 | True        |
| Synthetic Churn | tabular    | XGBoost             | classical_ml    | auroc            |      0.928 | 0.9043 |  0.9818 |       0.1361 |               7348.19  |     492.401 |           0.402 |   0.007422 |   nan     |         0.067  |                                                            |          0.938033 | True        |
| CIFAR-10 Subset | vision     | ConvNeXt-Tiny       | vision_backbone | accuracy         |      0.94  | 0.9405 |  0.998  |      84.1274 |                 11.887 |    2362.02  |         111.343 |  27.82     |     4.455 |       198.71   | Frozen pretrained backbone with logistic regression probe. |          0.9595   | True        |

## Failure Case Analysis

| dataset         | model_name          | sample_id   |   actual |   predicted |   confidence | context                                                                                 |
|:----------------|:--------------------|:------------|---------:|------------:|-------------:|:----------------------------------------------------------------------------------------|
| Synthetic Churn | Logistic Regression | tabular-0   |        1 |           0 |    0.423889  | tenure_months=25.38, monthly_charges=186.63, support_tickets=8.67, contract_score=3.85  |
| Synthetic Churn | Logistic Regression | tabular-2   |        1 |           0 |    0.145929  | tenure_months=34.3, monthly_charges=143.12, support_tickets=3.07, contract_score=0.53   |
| Synthetic Churn | Logistic Regression | tabular-8   |        1 |           0 |    0.29373   | tenure_months=20.94, monthly_charges=120.05, support_tickets=8.93, contract_score=-0.69 |
| Synthetic Churn | Logistic Regression | tabular-9   |        0 |           1 |    0.611262  | tenure_months=37.07, monthly_charges=197.27, support_tickets=11.54, contract_score=2.3  |
| Synthetic Churn | Logistic Regression | tabular-13  |        1 |           0 |    0.0654477 | tenure_months=15.88, monthly_charges=110.43, support_tickets=4.36, contract_score=2.28  |
| Synthetic Churn | Logistic Regression | tabular-21  |        1 |           0 |    0.124345  | tenure_months=17.17, monthly_charges=142.21, support_tickets=0.67, contract_score=2.37  |
| Synthetic Churn | Random Forest       | tabular-2   |        1 |           0 |    0.320976  | tenure_months=34.3, monthly_charges=143.12, support_tickets=3.07, contract_score=0.53   |
| Synthetic Churn | Random Forest       | tabular-8   |        1 |           0 |    0.249408  | tenure_months=20.94, monthly_charges=120.05, support_tickets=8.93, contract_score=-0.69 |
| Synthetic Churn | Random Forest       | tabular-13  |        1 |           0 |    0.435589  | tenure_months=15.88, monthly_charges=110.43, support_tickets=4.36, contract_score=2.28  |
| Synthetic Churn | Random Forest       | tabular-19  |        0 |           1 |    0.519538  | tenure_months=22.68, monthly_charges=31.49, support_tickets=5.24, contract_score=-3.99  |
| Synthetic Churn | Random Forest       | tabular-21  |        1 |           0 |    0.281367  | tenure_months=17.17, monthly_charges=142.21, support_tickets=0.67, contract_score=2.37  |
| Synthetic Churn | Random Forest       | tabular-22  |        1 |           0 |    0.264699  | tenure_months=22.7, monthly_charges=122.04, support_tickets=9.08, contract_score=-0.73  |