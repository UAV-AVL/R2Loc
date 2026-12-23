# Attribution and terms

R²Loc code is provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a noncommercial license. Dataset images and model weights remain subject to their respective source terms.

The two-view backbone and checkpoint structure are adapted from [reloc3r](https://github.com/ffrivera0/reloc3r). The transformer blocks, patch embedding, and 2D rotary encoding are adapted from [CroCo](https://github.com/naver/croco) and [DUSt3R](https://github.com/naver/dust3r). Geometry encodings and residual pose-head components acknowledge [MaRePo](https://github.com/nianticlabs/marepo). The vendored code has been reduced to inference components. Original copyright headers are retained.

The following upstream copyright and license statements are reproduced for these components.

## reloc3r

```text
Copyright [2024–present] 

Reloc3r is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 License.  

To view a copy of the CC BY-NC-SA 4.0, visit:  
https://creativecommons.org/licenses/by-nc-sa/4.0/
```

## CroCo license statement

```text
CroCo, Copyright (c) 2022-present Naver Corporation, is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 license.

A summary of the CC BY-NC-SA 4.0 license is located here:
	https://creativecommons.org/licenses/by-nc-sa/4.0/

The CC BY-NC-SA 4.0 license is located here:
	https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
	
	
SEE NOTICE BELOW WITH RESPECT TO THE FILE: models/pos_embed.py, models/blocks.py

***************************

NOTICE WITH RESPECT TO THE FILE: models/pos_embed.py

This software is being redistributed in a modifiled form. The original form is available here:

https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

This software in this file incorporates parts of the following software available here:

Transformer: https://github.com/tensorflow/models/blob/master/official/legacy/transformer/model_utils.py
available under the following license: https://github.com/tensorflow/models/blob/master/LICENSE

MoCo v3: https://github.com/facebookresearch/moco-v3
available under the following license: https://github.com/facebookresearch/moco-v3/blob/main/LICENSE

DeiT: https://github.com/facebookresearch/deit
available under the following license: https://github.com/facebookresearch/deit/blob/main/LICENSE


ORIGINAL COPYRIGHT NOTICE AND PERMISSION NOTICE AVAILABLE HERE IS REPRODUCE BELOW:

https://github.com/facebookresearch/mae/blob/main/LICENSE

Attribution-NonCommercial 4.0 International

***************************

NOTICE WITH RESPECT TO THE FILE: models/blocks.py

This software is being redistributed in a modifiled form. The original form is available here:

https://github.com/rwightman/pytorch-image-models

ORIGINAL COPYRIGHT NOTICE AND PERMISSION NOTICE AVAILABLE HERE IS REPRODUCE BELOW:

https://github.com/rwightman/pytorch-image-models/blob/master/LICENSE

Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/
```

## CroCo component notices

```text
CroCo
Copyright 2022-present NAVER Corp.

This project contains subcomponents with separate copyright notices and license terms. 
Your use of the source code for these subcomponents is subject to the terms and conditions of the following licenses.

====

facebookresearch/mae
https://github.com/facebookresearch/mae

Attribution-NonCommercial 4.0 International

====

rwightman/pytorch-image-models
https://github.com/rwightman/pytorch-image-models

Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/
```

## Dataset images

The gallery includes test image pairs from [AnyVisLoc](https://github.com/UAV-AVL/Benchmark), [OrthoLoC](https://github.com/deepscenario/OrthoLoC), [AerialExtreMatch](https://github.com/Xecades/AerialExtreMatch), [AirZoo](https://github.com/nudt-sawlab/AirZoo), [GeoRVLF](https://github.com/anbily/GeoRVLF_Dataset), and [UAVD4L](https://github.com/RingoWRW/UAVD4L). AEM-Ortho references are derived from AerialExtreMatch. Source dataset terms apply to these images.
