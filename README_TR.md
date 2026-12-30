![MNN](doc/banner.png)
---
[![Lisans](https://img.shields.io/github/license/alibaba/MNN)](LICENSE.txt)
[![Belgeler](https://img.shields.io/badge/Documentation-Read-green)](https://mnn-docs.readthedocs.io/en/latest/)
[![English Version](https://img.shields.io/badge/Language-English-green)](README.md)
[![簡體中文版本](https://img.shields.io/badge/Language-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-green)](README_CN.md)
[![繁體中文版本](https://img.shields.io/badge/Language-%E7%B9%81%E9%AB%94%E4%B8%AD%E6%96%87-green)](README_TW.md)
[![日本語バージョン](https://img.shields.io/badge/Language-%E6%97%A5%E6%9C%AC%E8%AA%9E-green)](README_JP.md)
[![MNN Ana Sayfası](https://img.shields.io/badge/Homepage-Visit-green)](http://www.mnn.zone)
[![zread](https://img.shields.io/badge/Zread-ask-green)](https://zread.ai/alibaba/MNN)

[![MNN Chat App](https://img.shields.io/badge/Apps-MNN_Chat-blue)](./apps/Android/MnnLlmChat/README.md)
[![TaoAvatar](https://img.shields.io/badge/Apps-MNN_TaoAvatar-blue)](./apps/Android/Mnn3dAvatar/README.md)
[![Sana](https://img.shields.io/badge/Apps-Sana_Image_Edit-blue)](./apps/sana/README.md)

## Haberler 🔥

- [2026/11/04] **MNN-Pocket-0.3B** modelini yayımladık: Çince/İngilizce yönerge takibi için **300M parametreli, mobil uygulamalara özgü bir dil modeli**. MNN ekibi; mimarisini, eğitim yöntemlerini ve çıkarım motorunu akıllı telefon uygulamalarının görev gereksinimleri ve kaynak bütçeleri etrafında birlikte tasarladı. **32K bağlam** destekler; INT4 (W4A16) QAT MNN derlemesi yalnızca **173 MB** yer kaplar ve **350 tok/s** çözümleme verimine iPhone 18 Pro üzerindeki testlerde ulaşır. **Apache 2.0** ile yayımlanmıştır.

  [ModelScope](https://modelscope.cn/collections/MNN/MNN-Pocket-03B) | [Hugging Face](https://huggingface.co/collections/taobao-mnn/mnn-pocket-03b) | [Teknik rapor](https://arxiv.org/pdf/2611.12311)

<details>
<summary> Geçmiş Haberler </summary>

- [2026/07/22] MNN 3.6.1, Qualcomm Hexagon DSP'lerinde hızlandırılmış model çıkarımı sağlayan yeni 🚀 Hexagon arka ucuyla yayımlandı. [Daha fazla bilgi](./source/backend/hexagon/README.md).

- [2026/03/05] Qwen3.5 Serisi desteği.
<p align="center">
  <img width="15%" alt="Simge"  src="https://meta.alicdn.com/data/mnn/assets/qwen35_1.jpg" style="margin: 0 10px;">
  <img width="15%" alt="Simge" src="https://meta.alicdn.com/data/mnn/assets/qwen35_2.jpg" style="margin: 0 10px;">
  <img width="15%" alt="Simge" src="https://meta.alicdn.com/data/mnn/assets/qwen35_3.jpg" style="margin: 0 10px;">
</p>

- [2026/02/13] MNN-Sana-Edit-V2 artık [uygulamalar](./apps/sana/README.md) üzerinden kullanılabilir; Sana tabanlı çizgi film tarzı fotoğraf düzenleme sunar.
<p align="center">
  <img width="80%" alt="Simge"  src="https://meta.alicdn.com/data/mnn/assets/sana_show_case.jpg" style="margin: 0 10px;">
</p>

- [2025/10/16] Qwen3-VL Serisi desteği.
- [2025/06/11] Yeni uygulama MNN TaoAvatar yayımlandı; 3DAvatar ile çevrimdışı konuşabilirsiniz; LLM, ASR, TTS, A2BS ve NNR modellerinin tümü cihazınızda yerel olarak çalışır!! [MNN TaoAvatar](./apps/Android/Mnn3dAvatar/README.md)
<p align="center">
  <img width="20%" alt="Simge"  src="https://meta.alicdn.com/data/mnn/avatar/avatar_demo.gif" style="margin: 0 10px;">
</p>

- [2025/05/12] Android uygulaması qwen2.5 omni 3b ve 7b desteği [MNN Chat App](./apps/Android/MnnLlmChat/README.md#releases).
<p align="center">
  <img width="20%" alt="Simge"  src="./apps/Android/MnnLlmChat/assets/image_home_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Simge" src="./apps/Android/MnnLlmChat/assets/image_sound_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Simge" src="./apps/Android/MnnLlmChat/assets/image_image_new.jpg" style="margin: 0 10px;">
</p>

- [2025/04/30] Android uygulaması qwen3 ve karanlık kip desteği [MNN Chat App](./apps/Android/MnnLlmChat/README.md#releases).
<p align="center">
  <img width="20%" alt="Simge"  src="https://meta.alicdn.com/data/mnn/qwen_3.gif" style="margin: 0 10px;">
</p>

- [2025/02/18] iOS çok kipli LLM uygulaması yayımlandı [MNN LLM iOS](./apps/iOS/MNNLLMChat/README.md).
<p align="center">
  <img width="20%" alt="Simge"  src="./apps/iOS/MNNLLMChat/assets/introduction.gif" style="margin: 0 10px;">
</p>

- [2025/02/11] Android uygulaması [deepseek r1 1.5b](./apps/Android/MnnLlmChat/README.md#releases) desteği.
<p align="center">
  <img width="20%" alt="Simge"  src="./apps/Android/MnnLlmChat/assets/deepseek_support.gif" style="margin: 0 10px;">
</p>

- [2025/01/23] Tam çok kipli LLM Android uygulamamızı yayımladık:[MNN-LLM-Android](./apps/Android/MnnLlmChat/README.md). Metinden metne, görüntüden metne, sesten metne ve metinden görüntüye üretim dahil.
<p align="center">
  <img width="20%" alt="Simge"  src="./apps/Android/MnnLlmChat/assets/image_home_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Simge" src="./apps/Android/MnnLlmChat/assets/image_diffusion_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Simge" src="./apps/Android/MnnLlmChat/assets/image_sound_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Simge" src="./apps/Android/MnnLlmChat/assets/image_image_new.jpg" style="margin: 0 10px;">
</p>
</details>

## Giriş
MNN, son derece verimli ve hafif bir derin öğrenme çerçevesidir. Derin öğrenme modellerinin çıkarımını ve eğitimini destekler; cihaz üzerinde çıkarım ve eğitimde sektör lideri performans sunar. Şu anda MNN, Taobao, Tmall, Youku, DingTalk, Xianyu gibi Alibaba Inc'in 30'dan fazla uygulamasına entegre edilmiştir; canlı yayın, kısa video çekimi, arama önerisi, görselle ürün arama, etkileşimli pazarlama, hak dağıtımı, güvenlik risk denetimi gibi 70'ten fazla kullanım senaryosunu kapsar. Ayrıca MNN, IoT gibi gömülü cihazlarda da kullanılır.

[MNN-LLM](./transformers/README.md), MNN motoru temel alınarak geliştirilmiş bir büyük dil modeli çalışma zamanı çözümüdür. Bu projenin amacı, LLM modellerini herkesin platformlarında(Cep Telefonu/PC/IOT) yerel olarak dağıtmaktır. Qianwen, Baichuan, Zhipu, LLAMA ve diğerleri gibi popüler büyük dil modellerini destekler. [MNN-LLM Kullanıcı kılavuzu](https://mnn-docs.readthedocs.io/en/latest/transformers/llm.html)

[MNN-Diffusion](https://github.com/alibaba/MNN/tree/master/transformers/diffusion), MNN motoru temel alınarak geliştirilmiş bir kararlı difüzyon modeli çalışma zamanı çözümüdür. Bu projenin amacı, kararlı difüzyon modellerini herkesin platformlarında yerel olarak dağıtmaktır. [MNN-Diffusion Kullanıcı kılavuzu](https://mnn-docs.readthedocs.io/en/latest/transformers/diffusion.html)

![mimari](doc/architecture.png)

Alibaba içinde [MNN](https://mp.weixin.qq.com/s/5I1ISpx8lQqvCS8tGd6EJw), cihaz-bulut işbirlikçi makine öğrenimi için ilk uçtan uca, genel amaçlı ve büyük ölçekli üretim sistemi olan [Walle](https://mp.weixin.qq.com/s/qpeCETty0BqqNJV9CMJafA) Sistemindeki hesaplama konteynerinin temel modülü olarak çalışır; bu sistem, önde gelen sistem konferansı OSDI’22'de yayımlanmıştır. MNN'nin temel tasarım ilkeleri ve kapsamlı karşılaştırma testi sonuçları (TensorFlow, TensorFlow Lite, PyTorch, PyTorch Mobile, TVM karşısında) OSDI makalesinde bulunabilir. Karşılaştırma testine ait betikler ve yönergeler “/benchmark” yoluna konmuştur. MNN veya Walle tasarımı araştırmanıza ya da üretim kullanımınıza yardımcı olursa, lütfen OSDI makalemizi aşağıdaki gibi alıntılayın:

    @inproceedings {proc:osdi22:walle,
        author = {Chengfei Lv and Chaoyue Niu and Renjie Gu and Xiaotang Jiang and Zhaode Wang and Bin Liu and Ziqi Wu and Qiulin Yao and Congyu Huang and Panos Huang and Tao Huang and Hui Shu and Jinde Song and Bin Zou and Peng Lan and Guohuan Xu and Fei Wu and Shaojie Tang and Fan Wu and Guihai Chen},
        title = {Walle: An {End-to-End}, {General-Purpose}, and {Large-Scale} Production System for {Device-Cloud} Collaborative Machine Learning},
        booktitle = {16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)},
        year = {2022},
        isbn = {978-1-939133-28-1},
        address = {Carlsbad, CA},
        pages = {249--265},
        url = {https://www.usenix.org/conference/osdi22/presentation/lv},
        publisher = {USENIX Association},
        month = jul,
    }


## Belgeler ve Workbench
MNN belgeleri [Read the docs](https://mnn-docs.readthedocs.io/en/latest) üzerinde yer alır.

Belgelerin html çıktısını derlemek için docs/README dosyasını da okuyabilirsiniz.

Önceden eğitilmiş modeller, görselleştirilmiş eğitim araçları ve modellerin cihazlara tek tıkla dağıtımını sağlayan MNN Workbench, [MNN ana sayfasından](http://www.mnn.zone) indirilebilir.

## Temel Özellikler
### Hafiflik
- Cihazlar için optimize edilmiştir, bağımlılığı yoktur, mobil cihazlara ve çeşitli gömülü cihazlara kolayca dağıtılabilir.
- iOS platformu: armv7+arm64 platformları için tüm seçenekler açık statik kitaplık boyutu yaklaşık 12MB, bağlanan yürütülebilir dosyalardaki boyut artışı yaklaşık 2M'dir.
- Android platformu: çekirdek so boyutu yaklaşık 800KB'dir (armv7a - c++_shared).
- MNN_BUILD_MINI kullanmak paket boyutunu yaklaşık 25% azaltabilir; sabit model girdi boyutu sınırlaması vardır
- FP16 / Int8 nicemlemeyi destekler, model boyutunu 50%-70% azaltabilir

### Çok Yönlülük
- `Tensorflow`, `Caffe`, `ONNX`,`Torchscripts` destekler ve `CNN`, `RNN`, `GAN`, `Transformer` gibi yaygın sinir ağlarını destekler.
- Çok girdili veya çok çıktılı yapay zeka modellerini, her türlü boyut biçimini, dinamik girdileri, controlflow'u destekler.
- MNN, yapay zeka modelinde kullanılan OP'lerin yaklaşık tamamını destekler. Dönüştürücü 178 `Tensorflow` OP, 52 `Caffe` OP, 163 `Torchscripts` OP, 158 `ONNX` OP destekler.
- iOS 8.0+, Android 4.3+ ve POSIX arayüzüne sahip gömülü cihazları destekler.
- Birden fazla cihazda hibrit hesaplamayı destekler. Şu anda CPU ve GPU desteklenir.


### Yüksek performans
- ARM / x64 CPU'dan tam yararlanmak için çekirdek hesaplamayı çok sayıda optimize edilmiş assembly koduyla uygular.
- Mobilde GPU çıkarımını desteklemek için Metal / OpenCL / Vulkan kullanır.
- Daha iyi performans için NVIDIA GPU'yu desteklemek üzere CUDA ve tensorcore kullanır
- Evrişim ve transpozisyon evrişim algoritmaları verimli ve kararlıdır. Winograd evrişim algoritması, 3x3,4x4,5x5,6x6,7x7 gibi daha iyi simetrik evrişimler için yaygın olarak kullanılır.
- Yeni mimari ARM v8.2 için, FP16 yarı duyarlıklı hesaplama desteğiyle iki kat hız artışı. 2.5 kat daha hızlı çalışma sağlar; ARM v8.2 ve VNNI üzerinde sdot kullanımıyla.

### Kullanım kolaylığı
- numpy gibi sayısal hesaplama yapmak için MNN OP'lerinin kullanımını destekler.
- OpenCV benzeri, yalnızca 100k boyutunda hafif görüntü işleme modülünü destekler.
- PC / mobilde model oluşturmayı ve eğitmeyi destekler.
- MNN Python API, makine öğrenimi mühendislerinin C++ koduna girmeden MNN ile kolayca çıkarım yapmasına, eğitim vermesine ve görüntü işlemesine yardımcı olur.

MNN'nin desteklediği Mimari / Hassasiyet aşağıda gösterilmiştir:

- S ：Desteklenir ve iyi çalışır, derinlemesine optimize edilmiştir, kullanılması önerilir
- A ：Desteklenir ve iyi çalışır, kullanılabilir
- B ：Desteklenir ancak hata vardır veya optimize edilmemiştir, kullanılması önerilmez
- C ：Desteklenmez

| Mimari / Hassasiyet |  | Normal | FP16 | BF16 | INT8 / INT4 |
| --- | --- | --- | --- | --- | --- |
| CPU | Native | B | C | B | B |
|  | x86/x64-SSE4.1 | A | C | C | A |
|  | x86/x64-AVX2 | S | C | C | A |
|  | x86/x64-AVX512 | S | C | C | S |
|  | ARMv7a | S | C | S | S |
|  | ARMv8 | S | S (ARMv8.2) | S(ARMv8.6) | S |
|  | ARMv9 (SME2) | S | S | B | S |
|  | RISC-V (RVV) | A | C | C | B |
| GPU | OpenCL | A | S | C | S |
|  | Vulkan | A | A | C | A |
|  | Metal | A | S | C | S |
|  | CUDA | A | S | C | A |
| NPU | CoreML | A | A | C | C |
|  | Hexagon | A | A | C | B |
|  | NeuroPilot | B | B | C | B |
|  | HIAI | A | C | C | C |
|  | NNAPI | B | B | C | B |
|  | QNN | C | B | C | A |

CoreML, `Precision_Normal` kipinde öncelikle FP16 MIL tensörleri ve ağırlıkları kullanır; `Precision_Low` ayrı bir yürütme yolu değildir. Core ML, her işlem için hesaplama cihazını seçer.

Hexagon, normal hassasiyetli ana makine girdisinde bile FP16 cihaz tensörleri kullanır.


ARMv9, ARMv8 yollarını kullanabilir; SME2 hızlandırması desteklenen bir CPU ve derleme yapılandırması gerektirir. BF16 mevcut ARM yolunu kullanır ve `MNN_SUPPORT_BF16` gerektirir. RISC-V IME2 optimizasyonları SpacemiT K3'ü hedefler.

INT8 / INT4 derecelendirmeleri, yalnızca ağırlık nicemlemesi dahil desteklenen nicemlenmiş model yollarını kapsar; her işleç için tam tamsayı yürütme anlamına gelmez. Hexagon LLM şu anda simetrik INT4 ağırlıkları ve FP16 aktivasyonları belgelemektedir. QNN desteği hedefe ve nicemleme yapılandırmasına bağlıdır.



## Araçlar

MNN (tensör hesaplama motoru) temel alınarak çıkarım, eğitim ve genel hesaplama için bir dizi araç sağladık.

- MNN-Converter: Tensorflow(lite), Caffe, ONNX, Torchscripts gibi diğer modelleri çıkarım için MNN modellerine dönüştürür. Ayrıca hesaplamayı azaltmak için çizge optimizasyonu yapar.
- MNN-Compress: Boyutu azaltmak ve performans / hızı artırmak için modeli sıkıştırır
- MNN-Express: controlflow içeren modelleri destekler, genel amaçlı hesaplama için MNN OP'lerini kullanır.
- MNN-CV: OpenCV benzeri bir kitaplık, ancak MNN tabanlıdır ve bu nedenle çok daha hafiftir.
- MNN-Train: MNN modelinin eğitimini destekler.

## MNN Topluluğunda Tartışma ve Yardım Alma

Grup tartışmaları ağırlıklı olarak Çincedir. Ancak İngilizce konuşanları da memnuniyetle karşılar ve yardımcı oluruz.

Dingtalk tartışma grupları:

Grup #4 (Müsait): 160170007549

Grup #3 (Dolu)

Grup #2 (Dolu): 23350225

Grup #1 (Dolu): 23329087

## Tarihsel Makale

MNN'nin ön sürümü, mobil çıkarım motoru olarak ve elle optimizasyona odaklanarak MLSys 2020'de de yayımlanmıştır. MNN daha önce araştırmanıza yardımcı olduysa lütfen makaleyi alıntılayın:


    @inproceedings{alibaba2020mnn,
      author = {Jiang, Xiaotang and Wang, Huan and Chen, Yiliu and Wu, Ziqi and Wang, Lichuan and Zou, Bin and Yang, Yafeng and Cui, Zongyang and Cai, Yu and Yu, Tianhang and Lv, Chengfei and Wu, Zhihua},
      title = {MNN: A Universal and Efficient Inference Engine},
      booktitle = {MLSys},
      year = {2020}
    }


## Lisans
Apache 2.0

## Teşekkür
MNN katılımcıları: Taobao Teknoloji Departmanı, Arama Mühendisliği Ekibi, DAMO Ekibi, Youku ve diğer Alibaba Group çalışanları.

MNN aşağıdaki projelere başvurur:
- [Caffe](https://github.com/BVLC/caffe)
- [flatbuffer](https://github.com/google/flatbuffers)
- [gemmlowp](https://github.com/google/gemmlowp)
- [Google Vulkan demo](http://www.github.com/googlesamples/android-vulkan-tutorials)
- [Halide](https://github.com/halide/Halide)
- [Mace](https://github.com/XiaoMi/mace)
- [ONNX](https://github.com/onnx/onnx)
- [protobuffer](https://github.com/protocolbuffers/protobuf)
- [skia](https://github.com/google/skia)
- [Tensorflow](https://github.com/tensorflow/tensorflow)
- [ncnn](https://github.com/Tencent/ncnn)
- [paddle-mobile](https://github.com/PaddlePaddle/paddle-mobile)
- [stb](https://github.com/nothings/stb)
- [rapidjson](https://github.com/Tencent/rapidjson)
- [pybind11](https://github.com/pybind/pybind11)
- [pytorch](https://github.com/pytorch/pytorch)
- [bolt](https://github.com/huawei-noah/bolt)
- [libyuv](https://chromium.googlesource.com/libyuv/libyuv)
- [libjpeg](https://github.com/libjpeg-turbo/libjpeg-turbo)
- [opencv](https://github.com/opencv/opencv)
- [onnxruntime](https://github.com/microsoft/onnxruntime)
