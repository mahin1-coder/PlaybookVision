# Input provenance

Status: basketball acquisition and two independent SHA-256 verification passes complete. This report makes no pipeline-performance claim.

Authoritative metadata: https://github.com/MCG-NJU/SportsMOT . The official public tree lacks the requested splits_txt/basketball.txt; README examples describe a generic train split. Used the user-authorized visual sport-classification fallback.

Mirror: https://huggingface.co/datasets/Lekim89/sportsmot , pinned revision 2993b47d4369fa70ea70afc8bc63b5964e556a81. Hellfire98/sportsmot supplied metadata and some classification previews but many CDN image objects returned 404. Full sequence provenance is in download-manifest.jsonl.

Basketball: 80 sequences / 67635 frames; 30 GT-backed sequences. Official test GT is unavailable for the other sequences. Total dataset plus generated MP4 bytes: 18426929863. Original frames retained.

SHA-256 manifest: `/Volumes/Untitled/playbookvision-data/sportsmot/SHA256SUMS`. Manifest SHA-256: `c62ab205c914a190c31ea881180039bce979e5a6684c8ebba6836f29592cd50c`. Both verification passes matched; hash mismatches: 0.

Visual sport records: `/Volumes/Untitled/playbookvision-data/sportsmot/source-discovery/classification.csv`. All 240 first-frame previews inspected in contact sheets; 10 seeded full-resolution checks, 0 disagreements. These checks assess sport categorization only.

License: SportsMOT, Creative Commons Attribution-NonCommercial 4.0 International (https://creativecommons.org/licenses/by-nc/4.0/). Official repository terms additionally prohibit distributing the dataset without prior written permission. Keep original frames and annotations out of the public code repository.

Citation: Yutao Cui, Chenkai Zeng, Xiaoyu Zhao, Yichun Yang, Gangshan Wu, and Limin Wang. “SportsMOT: A Large Multi-Object Tracking Dataset in Multiple Sports Scenes.” ICCV 2023. https://arxiv.org/abs/2304.05170 .

MP4 conversion: imageio-ffmpeg 0.8.2, libx264, CRF 18, yuv420p; frame rate from seqinfo.ini. Frame counts and opening decode verified by converter. MP4 SHA-256 values are included in the verified manifest.

| Sequence | Split | GT | Frames | FPS | Resolution | Duration (s) | MP4 SHA-256 |
|---|---|---|---:|---:|---|---:|---|
| v_-6Os86HzwCs_c001 | EVAL | available | 825 | 25 | 1280x720 | 33.00 | cfb0958846cf88585bff70fe077748472e1f1aff9a17168f54f28e2b93ee990f |
| v_-6Os86HzwCs_c003 | EVAL | available | 403 | 25 | 1280x720 | 16.12 | cbb66f6d570afafe69e29d7506173eb91ad00ace2bc0c2c35e96adebb0e46154 |
| v_-6Os86HzwCs_c007 | EVAL | available | 550 | 25 | 1280x720 | 22.00 | 473653dcc5832197e4ca1b66f9d62e0726aa8620239c4bf29b558b10b22bd672 |
| v_-6Os86HzwCs_c009 | EVAL | available | 500 | 25 | 1280x720 | 20.00 | c29d1911024ea5d7c44b40bc1546e7c72a0b1e629008dccb58d1781b0a125afe |
| v_-9kabh1K8UA_c008 | DEV | unavailable | 600 | 25 | 1280x720 | 24.00 | 0988df0a752001fad726b9475105702f1f9ac975d4e35a2df51d4fd26eb2956e |
| v_-9kabh1K8UA_c009 | DEV | unavailable | 1000 | 25 | 1280x720 | 40.00 | c80f52a638d8c46fea5abcfc45a159f7e25d10514c994afc89f2e83e4b8663b0 |
| v_-9kabh1K8UA_c010 | DEV | unavailable | 901 | 25 | 1280x720 | 36.04 | 7e3c81f13fef78cd7376824242056c86175ce41ce8376299ddccc4599e08ef5f |
| v_00HRwkvvjtQ_c001 | EVAL | available | 1162 | 25 | 1280x720 | 46.48 | dd083b482573989f8ca8baf4aa77e019145451adeebae3cc6ecb0ce63feb1199 |
| v_00HRwkvvjtQ_c003 | EVAL | available | 1161 | 25 | 1280x720 | 46.44 | d649e0a87e4b6c8d607f8c5fe0432a203e73fb6186bc1efe5412b79411184933 |
| v_00HRwkvvjtQ_c005 | EVAL | available | 594 | 25 | 1280x720 | 23.76 | ee2c7c2ff181273aa3476e1b409277009b1543b9718d8064b7bc1feaf3860d42 |
| v_00HRwkvvjtQ_c007 | EVAL | available | 707 | 25 | 1280x720 | 28.28 | 9b4ed7d7a47dfdfa1fd1352530a9b0c1aabfc6fa565070e21a48ba8badcf0b3e |
| v_00HRwkvvjtQ_c008 | EVAL | available | 972 | 25 | 1280x720 | 38.88 | 93bb95d39386664a6ec8f6d7bd1be9b31ba502d1e4fa1027e94d813d00e89877 |
| v_00HRwkvvjtQ_c011 | EVAL | available | 734 | 25 | 1280x720 | 29.36 | e15a632dadd7e5c24c5f46a8db7e3d087896e88825fd65aa226cedfbec4d613b |
| v_2BhBRkkAqbQ_c002 | EVAL | unavailable | 600 | 25 | 1280x720 | 24.00 | 6d466b0a72ab8c094b15ecf898e04addec8b611b840a468e0e1818ae89d017fa |
| v_2j7kLB-vEEk_c001 | DEV | available | 826 | 25 | 1280x720 | 33.04 | 2b5b95ed516cff307c1943048d0454444615fd0c3d9c032fafcde527bd54391e |
| v_2j7kLB-vEEk_c002 | DEV | available | 1176 | 25 | 1280x720 | 47.04 | f9c3a6180dcef17aaeda48b57d813b982d64d18b0dda4547d4d79fb38ea5a15e |
| v_2j7kLB-vEEk_c005 | DEV | available | 1197 | 25 | 1280x720 | 47.88 | 770d6b02b21843d1ed962d4da643a953d9e27ab0524ca6160a9a734b4ddfb3f9 |
| v_2j7kLB-vEEk_c007 | DEV | available | 726 | 25 | 1280x720 | 29.04 | 4960f197289f9c7ae70619041c727bb94d52a1b335b96580372576af245ffc24 |
| v_2j7kLB-vEEk_c009 | DEV | available | 1825 | 25 | 1280x720 | 73.00 | 6ef6b62dfdcde58b51008c9f10ccc52cca1ff625ea82d633d5630ee1a4ab1734 |
| v_2j7kLB-vEEk_c010 | DEV | available | 651 | 25 | 1280x720 | 26.04 | 769b8dc687c3eed2df189681b1a724b6cc7b07684eca7916a07e85120869c04d |
| v_42VrMbd68Zg_c003 | DEV | unavailable | 3676 | 25 | 1280x720 | 147.04 | b3f6d0103ca12008979f63774800c59b1b6b4c68b5963ff2fd427d6ba1e07d0d |
| v_42VrMbd68Zg_c004 | DEV | unavailable | 875 | 25 | 1280x720 | 35.00 | 4daf77236e1d0b44c3fb0d5e7c9c93e6ee7bc9925d1395a8aca2f27b3e53e760 |
| v_42VrMbd68Zg_c011 | DEV | unavailable | 1051 | 25 | 1280x720 | 42.04 | 3f8697fcd5f596d91b9a846e8bcbfe369e921ee53fdd71fb0f80ff30d920edfc |
| v_42VrMbd68Zg_c012 | DEV | unavailable | 875 | 25 | 1280x720 | 35.00 | 127ca0d0c4afdec5eb3b1397583155202ec29e0dfb08bc70cb28a934360e385c |
| v_4LXTUim5anY_c002 | DEV | available | 876 | 25 | 1280x720 | 35.04 | 88d11f1f098cba272aaa4a122afe9034aedd0ee4e16e9f60820839ec1dd27cc2 |
| v_4LXTUim5anY_c003 | DEV | available | 702 | 25 | 1280x720 | 28.08 | fe3d30cbfebc943c9360344a875bc064cbdcd94f84478f47022715c66d54811f |
| v_4LXTUim5anY_c010 | DEV | available | 526 | 25 | 1280x720 | 21.04 | df0430e20b1981963cfdee4c3b1d2697c63ef5a2a505e9a23ad2c0c12989f19b |
| v_4LXTUim5anY_c012 | DEV | available | 875 | 25 | 1280x720 | 35.00 | 44673753903807c626eaac3e1ad1665c361c0591c216e6878fe34a55154c3539 |
| v_4LXTUim5anY_c013 | DEV | available | 726 | 25 | 1280x720 | 29.04 | 89729a0d1124b33239e31cbd8206c4b6ecac1a9d4c61197eb2aafa10b50690ed |
| v_4r8QL_wglzQ_c001 | DEV | available | 886 | 25 | 1280x720 | 35.44 | f30acde01145f402498e3b0c38f25ae72b373e3f1b45d798250203fb4fef3fa7 |
| v_5ekaksddqrc_c001 | EVAL | available | 550 | 25 | 1280x720 | 22.00 | 4b34fae2022021f7cf4822f33ef1dfc7e8029a3cedb137504fb1c1227ea4dbda |
| v_5ekaksddqrc_c002 | EVAL | available | 632 | 25 | 1280x720 | 25.28 | 32ab6144539acea8e8e763eb1c70f2f60160ad2c4ad9f859ee6e9bb76944a35b |
| v_5ekaksddqrc_c003 | EVAL | available | 1215 | 25 | 1280x720 | 48.60 | 43701d121e97613cb903ff53f6b3c8e41389aec2ab86da78ce26a22f609cc625 |
| v_5ekaksddqrc_c004 | EVAL | available | 824 | 25 | 1280x720 | 32.96 | b9024ec671b6ef0bb1e68bae9f4de8bcd129c386ffa54a53c3e0cda66fac8c49 |
| v_5ekaksddqrc_c005 | EVAL | available | 1000 | 25 | 1280x720 | 40.00 | a1fc17ab97ee0476afa75f7d5a3d2e4ba040fd8e86948e4c770af7e7193c89bc |
| v_6OLC1-bhioc_c001 | DEV | unavailable | 1126 | 25 | 1280x720 | 45.04 | c06d55843d8e7ea82941405d112ab4657dd43d969b3478ecc52271d434c04602 |
| v_6OLC1-bhioc_c003 | DEV | unavailable | 1576 | 25 | 1280x720 | 63.04 | cb168a234efdc4dd1cacd18228d9683973e814072c3e3c7d89f5559ad27116b1 |
| v_6OLC1-bhioc_c005 | DEV | unavailable | 1401 | 25 | 1280x720 | 56.04 | d065acbd4b98a081953ec6ac456d8932e9b2a285a6840ab9f191852d280fa749 |
| v_6OLC1-bhioc_c007 | DEV | unavailable | 726 | 25 | 1280x720 | 29.04 | 3b4613f31dc1fafd119b871417cfcc662a28deec0dafcb748d98c56ad5c6011c |
| v_6OLC1-bhioc_c008 | DEV | unavailable | 576 | 25 | 1280x720 | 23.04 | 9ac4ad738d7ddde25fa1696b5c7ae5f2182a10af182e74dafedc77332e8a6150 |
| v_6OLC1-bhioc_c009 | DEV | unavailable | 501 | 25 | 1280x720 | 20.04 | e6ce6a4ab02f0f1b20d325e1c3fbea2f4e5f15d0ae31f19c80154664cfd9ca44 |
| v_6OLC1-bhioc_c011 | DEV | unavailable | 975 | 25 | 1280x720 | 39.00 | d07d4d7b38c43c3e3b5a3a6e05a4404fad9b46be0879afc0737bdbef3681a410 |
| v_6OLC1-bhioc_c012 | DEV | unavailable | 951 | 25 | 1280x720 | 38.04 | 8c42aa1d11ffbbcc6a0247d8ab917978416aac8c7ac7900e53ac0e811b702416 |
| v_6OLC1-bhioc_c013 | DEV | unavailable | 976 | 25 | 1280x720 | 39.04 | 921120701bf64369a8919472be8b0ea8dee8883639188a1a3bea2a709d77d974 |
| v_6OLC1-bhioc_c014 | DEV | unavailable | 576 | 25 | 1280x720 | 23.04 | c36ddd4a065bb853ac0855f43522480ed7171662a829298cf73db9d32b211686 |
| v_6oTxfzKdG6Q_c004 | DEV | unavailable | 600 | 25 | 1280x720 | 24.00 | df40d0cb0dda113410171258dffdf3607187148eb3b337ee67f1b0e29b2239bb |
| v_6oTxfzKdG6Q_c015 | DEV | unavailable | 1000 | 25 | 1280x720 | 40.00 | 1b1f9e1d96b114864a68ba2671b873e2182a650b9858e8e007fe3b466aa3a284 |
| v_7FTsO8S3h88_c001 | EVAL | unavailable | 544 | 25 | 1280x720 | 21.76 | e8f74b8ac69794966a7747e8624a6a4f77f4360e9bbddcb786f661c4a5a707df |
| v_7FTsO8S3h88_c004 | EVAL | unavailable | 726 | 25 | 1280x720 | 29.04 | 35576ad23e3c0d971350899a9d91de4d56305eb61b62fe86b9e40c6c596caba6 |
| v_7FTsO8S3h88_c005 | EVAL | unavailable | 1075 | 25 | 1280x720 | 43.00 | 323157337f0f8d6fc5114b811eb5d31c28dd08237d74dacb653c14f74c304894 |
| v_7FTsO8S3h88_c006 | EVAL | unavailable | 901 | 25 | 1280x720 | 36.04 | eae14828d60ef3149c72a642a4c85d3adbb19443564c4f192a97f7fe25dc5717 |
| v_7FTsO8S3h88_c007 | EVAL | unavailable | 752 | 25 | 1280x720 | 30.08 | d5018d00840715fb432bf7fe46c1e1a8a76a0cf78699877de9ba49fa5090974f |
| v_7FTsO8S3h88_c008 | EVAL | unavailable | 826 | 25 | 1280x720 | 33.04 | 55bc7c17ba47c72a713db93aebf48c6d70ceb91aff31a653a20807a17bf6120b |
| v_82WN8C8qJmI_c002 | DEV | unavailable | 925 | 25 | 1280x720 | 37.00 | 146ab28fcd2f872132335cc55fcfb806d6b6f6005a0a2de1abe205bf60a610a2 |
| v_82WN8C8qJmI_c003 | DEV | unavailable | 593 | 25 | 1280x720 | 23.72 | 91db524b757c186764a7e70e21d419b072b54e5ea3b2d51cd43bb930cb1b0a1d |
| v_82WN8C8qJmI_c004 | DEV | unavailable | 1376 | 25 | 1280x720 | 55.04 | 0671a3e8157e338db04fbd04c1d1c7ca42c3a12f578ca46612c16b0cd774e101 |
| v_82WN8C8qJmI_c005 | DEV | unavailable | 476 | 25 | 1280x720 | 19.04 | 858c287deaa030440ab4d413868e54ad1fe17903bc9546d584a8c58ed652b1bf |
| v_82WN8C8qJmI_c014 | DEV | unavailable | 621 | 25 | 1280x720 | 24.84 | 152833abd1fbd8b6298e2525764b3e410d4c6689d93aa61babe8893a8a3ddaaf |
| v_A4OJhlI6hgc_c001 | DEV | unavailable | 900 | 25 | 1280x720 | 36.00 | e7e1428afea680fa3578a317a535ba92efaf055e59fff44d83e4edd0e3053278 |
| v_A4OJhlI6hgc_c002 | DEV | unavailable | 1350 | 25 | 1280x720 | 54.00 | 7011c3cc8539591c36dc8efa305cdd421396bafa6ed6f45ab85d71d1d9244b9f |
| v_A4OJhlI6hgc_c003 | DEV | unavailable | 575 | 25 | 1280x720 | 23.00 | 49e816b71802d76fab13b45adc0c48cd6b57678229b60f5436bb169861ff73cb |
| v_A4OJhlI6hgc_c005 | DEV | unavailable | 925 | 25 | 1280x720 | 37.00 | befe887f2b098dd80946a6e6055976fac264990d80f2235892899b654d6b2a66 |
| v_A4OJhlI6hgc_c601 | DEV | unavailable | 500 | 25 | 1280x720 | 20.00 | c47c50c62eccbfa492d4b8142d058b24013da3dc14a7d9d075c95ec00e21de2d |
| v_BdD9xu0E2H4_c003 | EVAL | unavailable | 825 | 25 | 1280x720 | 33.00 | 510db7ffd259de168e0b2e007a98deafcb9aebc7f082bc562f1dcb5e8b015c69 |
| v_BdD9xu0E2H4_c004 | EVAL | unavailable | 575 | 25 | 1280x720 | 23.00 | 171dda20fe412f580729fd5ed5f323a1cbcb75c072f6ee6621a452ec25b1007f |
| v_BdD9xu0E2H4_c006 | EVAL | unavailable | 525 | 25 | 1280x720 | 21.00 | 49aba82b1526f304b3e41a856f8c7646d320cb5554d3617e7de8b36829d0fd6a |
| v_BdD9xu0E2H4_c010 | EVAL | unavailable | 499 | 25 | 1280x720 | 19.96 | f5eee26daed5f1eb7e7b890996258b7039ae3a394ff32fdf3f73792505bc97f2 |
| v_BdD9xu0E2H4_c011 | EVAL | unavailable | 750 | 25 | 1280x720 | 30.00 | 01333f1131aa13288b6c51ef45711030415bbd0c20efbba71dd44505288615c6 |
| v_BdD9xu0E2H4_c013 | EVAL | unavailable | 900 | 25 | 1280x720 | 36.00 | df55d3f0e120a629fd1735aafd338cd25883b5a2cb1c418b2a158961a34bef15 |
| v_BgwzTUxJaeU_c008 | DEV | available | 500 | 25 | 1280x720 | 20.00 | bdd90343edcf0ac13b5b790310c89f8d91d9d2d87c77e5f12e10f7ad24003fd1 |
| v_BgwzTUxJaeU_c012 | DEV | available | 620 | 25 | 1280x720 | 24.80 | 448e06bd40b2e1b4e1f175a7ba4639f9bbd56a4df401e612ad15a0fd8441e6a2 |
| v_BgwzTUxJaeU_c014 | DEV | available | 1000 | 25 | 1280x720 | 40.00 | b479d39fa8002878a2dba850f5407b8cc09ad16725b025056c8aa3f753d0652f |
| v_aVfJwdQxCsU_c001 | DEV | unavailable | 763 | 25 | 1280x720 | 30.52 | 36a790c4094e22cf16970171ab691732278e5c7130fea12569207c1b684be114 |
| v_aVfJwdQxCsU_c007 | DEV | unavailable | 525 | 25 | 1280x720 | 21.00 | 722f6968681d98ffd2abe5c8d99c694d95199e9e57a591e432f2f47d47672851 |
| v_aVfJwdQxCsU_c015 | DEV | unavailable | 725 | 25 | 1280x720 | 29.00 | 90f70129b63eef5d4a711d84d592cd3c813f38c1e686eebeb8c08fc979cc5a34 |
| v_bQNDRprvpus_c001 | EVAL | unavailable | 802 | 25 | 1280x720 | 32.08 | f87908611e2d0c65c40b3ae83cc0390d31dca27a5a02a3e7f504b846cc96ac22 |
| v_bQNDRprvpus_c003 | EVAL | unavailable | 501 | 25 | 1280x720 | 20.04 | 41097118b88e1c59dde2fe8b89753f348ee8d6912814b443b955d076dd5117bd |
| v_bQNDRprvpus_c005 | EVAL | unavailable | 576 | 25 | 1280x720 | 23.04 | 0464dc9929adcca5f734224e37ff98abe60702f56ed07dd2bcd7615a42b12850 |
| v_bQNDRprvpus_c007 | EVAL | unavailable | 551 | 25 | 1280x720 | 22.04 | ede0f491c935c116754aad1ec5e64781c68f6990373893a8a3d8556acd918e5d |
| v_bQNDRprvpus_c008 | EVAL | unavailable | 550 | 25 | 1280x720 | 22.00 | bde5666fa379f2efe4cd89327a12ca2763830d78bea387a72dc85086b1853906 |
