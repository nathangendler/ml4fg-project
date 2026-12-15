# Held-out lineage headline

Held-out-stratum test metacells. Pearson, AUROC and auPR are per-region means over regions that vary; BCE is pooled. The lineage contrast is the combined stratum's cross-fitted one. Each value is followed by its ceiling in brackets; a dash is unavailable.

| size | fold | grid | model | role | pearson | auroc | auprc | bce | contrast |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1 | test_metacells_x_chr8_chr9 | adaln_reg_s0_v2-size10-deviation | model | 0.005 (0.150) | 0.503 (0.903) | 0.098 (0.303) | 0.237 (0.142) | 0.152 (0.980) |
| 10 | 1 | test_metacells_x_train_chroms | adaln_reg_s0_v2-size10-deviation | model | 0.004 (0.152) | 0.502 (0.901) | 0.100 (0.302) | 0.222 (0.148) | -0.305 (0.990) |
| 10 | 1 | test_metacells_x_chr8_chr9 | main_reg_s0_v2-size10-deviation | model | 0.009 (0.150) | 0.507 (0.903) | 0.100 (0.303) | 0.240 (0.142) | 0.163 (0.980) |
| 10 | 1 | test_metacells_x_train_chroms | main_reg_s0_v2-size10-deviation | model | 0.011 (0.152) | 0.507 (0.901) | 0.103 (0.302) | 0.226 (0.148) | -0.431 (0.990) |
| 10 | 1 | test_metacells_x_chr8_chr9 | xchrom_tf_s0_v2-size10-deviation | model | 0.008 (0.150) | 0.496 (0.903) | 0.099 (0.303) | 0.238 (0.142) | 0.195 (0.980) |
| 10 | 1 | test_metacells_x_train_chroms | xchrom_tf_s0_v2-size10-deviation | model | 0.013 (0.152) | 0.502 (0.901) | 0.102 (0.302) | 0.222 (0.148) | -0.335 (0.990) |
| 10 | 1 | test_metacells_x_chr8_chr9 | region_mean | oracle | 0.000 (0.150) | 0.500 (0.903) | 0.092 (0.303) | 0.214 (0.142) | 0.003 (0.980) |
| 10 | 1 | test_metacells_x_train_chroms | region_mean | competitor | 0.000 (0.152) | 0.500 (0.901) | 0.095 (0.302) | 0.221 (0.148) | 0.005 (0.990) |
| 10 | 1 | test_metacells_x_chr8_chr9 | rna_knn | unavailable | - (-) | - (-) | - (-) | - (-) | - (-) |
| 10 | 1 | test_metacells_x_train_chroms | rna_knn | competitor | 0.016 (0.152) | 0.507 (0.901) | 0.106 (0.302) | 0.225 (0.148) | 0.084 (0.990) |
| 10 | 1 | test_metacells_x_chr8_chr9 | type_mean | oracle | - (-) | - (-) | - (-) | - (-) | - (-) |
| 10 | 1 | test_metacells_x_train_chroms | type_mean | competitor | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 1 | test_metacells_x_chr8_chr9 | adaln_reg_s0_v2-size30-deviation | model | -0.077 (0.248) | 0.483 (0.816) | 0.100 (0.158) | 0.233 (0.169) | 0.141 (0.980) |
| 30 | 1 | test_metacells_x_train_chroms | adaln_reg_s0_v2-size30-deviation | model | -0.086 (0.247) | 0.482 (0.813) | 0.101 (0.160) | 0.222 (0.176) | -0.213 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | adaln_reg_s0_v2-size30-plain | model | 0.015 (0.248) | 0.501 (0.816) | 0.095 (0.158) | 0.237 (0.169) | 0.144 (0.980) |
| 30 | 1 | test_metacells_x_train_chroms | adaln_reg_s0_v2-size30-plain | model | 0.022 (0.247) | 0.501 (0.813) | 0.099 (0.160) | 0.233 (0.176) | -0.189 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | main_reg_s0_v2-size30-deviation | model | -0.021 (0.248) | 0.495 (0.816) | 0.093 (0.158) | 0.239 (0.169) | 0.047 (0.980) |
| 30 | 1 | test_metacells_x_train_chroms | main_reg_s0_v2-size30-deviation | model | -0.018 (0.247) | 0.497 (0.813) | 0.097 (0.160) | 0.223 (0.176) | -0.422 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | main_reg_s0_v2-size30-plain | model | -0.007 (0.248) | 0.501 (0.816) | 0.098 (0.158) | 0.230 (0.169) | 0.208 (0.980) |
| 30 | 1 | test_metacells_x_train_chroms | main_reg_s0_v2-size30-plain | model | -0.009 (0.247) | 0.502 (0.813) | 0.101 (0.160) | 0.228 (0.176) | -0.257 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | xchrom_tf_s0_v2-size30-deviation | model | -0.014 (0.248) | 0.497 (0.816) | 0.096 (0.158) | 0.231 (0.169) | 0.154 (0.980) |
| 30 | 1 | test_metacells_x_train_chroms | xchrom_tf_s0_v2-size30-deviation | model | -0.011 (0.247) | 0.499 (0.813) | 0.099 (0.160) | 0.222 (0.176) | -0.130 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | xchrom_tf_s0_v2-size30-plain | model | 0.033 (0.248) | 0.498 (0.816) | 0.096 (0.158) | 0.234 (0.169) | 0.148 (0.980) |
| 30 | 1 | test_metacells_x_train_chroms | xchrom_tf_s0_v2-size30-plain | model | 0.044 (0.247) | 0.502 (0.813) | 0.099 (0.160) | 0.235 (0.176) | 0.008 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | region_mean | oracle | 0.000 (0.248) | 0.500 (0.816) | 0.090 (0.158) | 0.212 (0.169) | -0.003 (0.980) |
| 30 | 1 | test_metacells_x_train_chroms | region_mean | competitor | 0.000 (0.247) | 0.500 (0.813) | 0.094 (0.160) | 0.219 (0.176) | -0.009 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | rna_knn | unavailable | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 1 | test_metacells_x_train_chroms | rna_knn | competitor | 0.036 (0.247) | 0.511 (0.813) | 0.099 (0.160) | 0.223 (0.176) | 0.134 (0.989) |
| 30 | 1 | test_metacells_x_chr8_chr9 | type_mean | oracle | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 1 | test_metacells_x_train_chroms | type_mean | competitor | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 2 | test_metacells_x_chr8_chr9 | adaln_reg_s0_v2-size30-plain | model | 0.011 (0.185) | 0.506 (0.803) | 0.099 (0.172) | 0.274 (0.202) | 0.386 (0.992) |
| 30 | 2 | test_metacells_x_train_chroms | adaln_reg_s0_v2-size30-plain | model | 0.011 (0.188) | 0.505 (0.801) | 0.100 (0.173) | 0.271 (0.204) | 0.543 (0.998) |
| 30 | 2 | test_metacells_x_chr8_chr9 | main_reg_s0_v2-size30-plain | model | 0.039 (0.185) | 0.509 (0.803) | 0.096 (0.172) | 0.281 (0.202) | 0.098 (0.992) |
| 30 | 2 | test_metacells_x_train_chroms | main_reg_s0_v2-size30-plain | model | 0.042 (0.188) | 0.510 (0.801) | 0.098 (0.173) | 0.278 (0.204) | 0.401 (0.998) |
| 30 | 2 | test_metacells_x_chr8_chr9 | xchrom_tf_s0_v2-size30-plain | model | -0.012 (0.185) | 0.501 (0.803) | 0.098 (0.172) | 0.285 (0.202) | 0.142 (0.992) |
| 30 | 2 | test_metacells_x_train_chroms | xchrom_tf_s0_v2-size30-plain | model | -0.010 (0.188) | 0.501 (0.801) | 0.099 (0.173) | 0.282 (0.204) | 0.627 (0.998) |
| 30 | 2 | test_metacells_x_chr8_chr9 | region_mean | oracle | 0.000 (0.185) | 0.500 (0.803) | 0.094 (0.172) | 0.270 (0.202) | 0.004 (0.992) |
| 30 | 2 | test_metacells_x_train_chroms | region_mean | competitor | 0.000 (0.188) | 0.500 (0.801) | 0.095 (0.173) | 0.270 (0.204) | 0.023 (0.998) |
| 30 | 2 | test_metacells_x_chr8_chr9 | rna_knn | unavailable | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 2 | test_metacells_x_train_chroms | rna_knn | competitor | 0.038 (0.188) | 0.505 (0.801) | 0.098 (0.173) | 0.254 (0.204) | 0.877 (0.998) |
| 30 | 2 | test_metacells_x_chr8_chr9 | type_mean | oracle | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 2 | test_metacells_x_train_chroms | type_mean | competitor | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 3 | test_metacells_x_chr8_chr9 | adaln_reg_s0_v2-size30-plain | model | 0.013 (0.266) | 0.491 (0.817) | 0.094 (0.141) | 0.191 (0.143) | 0.397 (0.963) |
| 30 | 3 | test_metacells_x_train_chroms | adaln_reg_s0_v2-size30-plain | model | 0.019 (0.263) | 0.492 (0.813) | 0.097 (0.144) | 0.188 (0.152) | 0.465 (0.985) |
| 30 | 3 | test_metacells_x_chr8_chr9 | main_reg_s0_v2-size30-plain | model | -0.041 (0.266) | 0.482 (0.817) | 0.089 (0.141) | 0.194 (0.143) | 0.338 (0.963) |
| 30 | 3 | test_metacells_x_train_chroms | main_reg_s0_v2-size30-plain | model | -0.043 (0.263) | 0.482 (0.813) | 0.092 (0.144) | 0.196 (0.152) | 0.252 (0.985) |
| 30 | 3 | test_metacells_x_chr8_chr9 | xchrom_tf_s0_v2-size30-plain | model | -0.068 (0.266) | 0.487 (0.817) | 0.087 (0.141) | 0.194 (0.143) | 0.309 (0.963) |
| 30 | 3 | test_metacells_x_train_chroms | xchrom_tf_s0_v2-size30-plain | model | -0.069 (0.263) | 0.485 (0.813) | 0.090 (0.144) | 0.199 (0.152) | 0.255 (0.985) |
| 30 | 3 | test_metacells_x_chr8_chr9 | region_mean | oracle | 0.000 (0.266) | 0.500 (0.817) | 0.085 (0.141) | 0.178 (0.143) | 0.003 (0.963) |
| 30 | 3 | test_metacells_x_train_chroms | region_mean | competitor | 0.000 (0.263) | 0.500 (0.813) | 0.088 (0.144) | 0.187 (0.152) | 0.015 (0.985) |
| 30 | 3 | test_metacells_x_chr8_chr9 | rna_knn | unavailable | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 3 | test_metacells_x_train_chroms | rna_knn | competitor | 0.020 (0.263) | 0.506 (0.813) | 0.093 (0.144) | 0.177 (0.152) | 0.835 (0.985) |
| 30 | 3 | test_metacells_x_chr8_chr9 | type_mean | oracle | - (-) | - (-) | - (-) | - (-) | - (-) |
| 30 | 3 | test_metacells_x_train_chroms | type_mean | competitor | - (-) | - (-) | - (-) | - (-) | - (-) |
