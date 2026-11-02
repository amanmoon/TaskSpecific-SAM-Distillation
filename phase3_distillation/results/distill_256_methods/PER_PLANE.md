# Dice by modality and slice plane

```
                   CT axial (n=71)  CT sagittal (n=1)  MRI axial (n=94)  MRI coronal (n=44)  MRI sagittal (n=4)     CT    MRI   mean  MRI recall  MRI precision  MRI small  MRI fails (<0.5)
run                                                                                                                                                                                         
unet__cwd                    0.952              0.014             0.843               0.724               0.385  0.939  0.793  0.866       0.847          0.793      0.731                10
unet__hard_kd                0.955              0.000             0.852               0.696               0.318  0.942  0.789  0.865       0.798          0.827      0.722                14
unet__boundary_kd            0.954              0.000             0.850               0.700               0.314  0.941  0.789  0.865       0.817          0.806      0.696                15
unet__ds_kd                  0.954              0.003             0.841               0.709               0.335  0.941  0.786  0.863       0.805          0.815      0.700                14
unet_base_kd                 0.953              0.003             0.850               0.689               0.276  0.940  0.784  0.862       0.806          0.805      0.686                18
```
