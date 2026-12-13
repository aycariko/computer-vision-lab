# Image Captioning – Attention Tabanlı Görüntü Altyazılama (Flickr30k)

Bu proje, bir görüntüyü girdi olarak alıp o görüntüyü anlatan bir İngilizce cümle (caption) üreten **Encoder–Decoder + Attention** mimarisini PyTorch ile sıfırdan uygular. Eğitim ve değerlendirme [Flickr30k](https://www.kaggle.com/datasets/adityajn105/flickr30k) veri seti üzerinde yapılmıştır.

Tüm kod tek bir not defterinde toplanmıştır: `Image_Captioning.ipynb`

## Öne Çıkanlar

- **Encoder:** ImageNet üzerinde önceden eğitilmiş, dondurulmuş (frozen) **ResNet-50** + 512 boyutlu doğrusal projeksiyon. Son konvolüsyon çıktısı 7×7 = 49 bölgesel özellik vektörüne dönüştürülür.
- **Attention:** Bahdanau tarzı (additive) dikkat mekanizması. Her kelime üretilirken görüntünün hangi bölgesine bakılacağı öğrenilir.
- **Decoder:** `LSTMCell` tabanlı, her adımda `[kelime embedding'i ; attention context vektörü]` girdisini kullanan dil modeli.
- **Çıkarım:** Greedy arama ve **beam search** (varsayılan `beam_size=3`, `<unk>` token'ı engellenir).
- **Değerlendirme:** BLEU-1 ve BLEU-4 (NLTK `corpus_bleu`).
- **Görselleştirme:** Her üretilen kelime için attention ısı haritası (7×7 → 224×224 bilinear interpolasyon).

## Mimari

```
Görüntü (3×224×224)
      │
 ResNet-50 (frozen, son iki katman hariç)
      │
 49 × 2048 özellik  ──►  Linear  ──►  49 × 512
                                        │
                      ┌─────────────────┤
                      ▼                 │
   h(t-1) ──►  Attention  ──► context(t) (512)
                      │
 [embedding(w(t-1)) ; context(t)]
                      │
                  LSTMCell (hidden=512)
                      │
                 Dropout → Linear → softmax → w(t)
```

Başlangıç gizli durumları (`h0`, `c0`), encoder özelliklerinin ortalamasından `Linear + tanh` ile üretilir.

## Veri Seti

| Bilgi | Değer |
|---|---|
| Veri seti | Flickr30k (`adityajn105/flickr30k`, Kaggle) |
| Toplam görüntü | 31.783 |
| Görüntü başına caption | 5 |
| Eğitim / Doğrulama | 25.426 / 6.357 görüntü (%80 / %20, `seed=42`) |
| Vocabulary boyutu | 6.954 (min. kelime frekansı = 5) |

Özel token'lar: `pad`, `startofseq`, `endofseq`, `unk`.

`flickr30k/` klasöründe `Images/` ve `captions.txt` yoksa not defteri veriyi `kagglehub` ile otomatik indirir (yaklaşık 8 GB).

## Hiperparametreler

| Parametre | Değer |
|---|---|
| `EMBED_DIM` | 256 |
| `HIDDEN_DIM` | 512 |
| `LEARNING_RATE` | 3e-4 (Adam) |
| `WEIGHT_DECAY` | 1e-5 |
| `BATCH_SIZE` | 64 |
| `EPOCHS` | 20 |
| `DROPOUT_RATE` | 0.5 |
| `MAX_SEQ_LENGTH` | 25 |
| `BEAM_SIZE` | 3 |
| Gradient clipping | `max_norm=5.0` |
| Loss | `CrossEntropyLoss(ignore_index=pad)` |

Toplam parametre sayısı **33.581.419**, bunların **10.073.387**'si eğitilebilirdir (ResNet-50 dondurulmuştur).

## Sonuçlar

**Eğitim:** En iyi doğrulama kaybı **13. epoch**'ta elde edilmiştir (`val_loss = 2.937`). Sonraki epoch'larda eğitim kaybı düşmeye devam ederken (20. epoch'ta 2.540) doğrulama kaybı iyileşmemiş, 2.94–2.95 aralığında kalmıştır. Bu hafif bir **overfitting** işaretidir; çıkarımda `best_checkpoint.pth` kullanılır.

**BLEU skorları** (doğrulama kümesinden ilk 300 görüntü):

| Arama yöntemi | BLEU-1 | BLEU-4 |
|---|---|---|
| Greedy (`beam_size=1`) | 0.6143 | 0.2087 |
| Beam Search (`beam_size=3`) | **0.6200** | **0.2224** |

**Örnek çıktı:**

- Tahmin: `a group of people are sitting around a table`
- Gerçek: *"A group of men and women are sitting at a long table with papers ."*

Ayrıca 50 doğrulama görüntüsü için üretilen caption'ların 50'si de benzersizdir. Bu, modelin her görüntüye aynı cümleyi üretmediğini gösterir.

## Kurulum

```bash
pip install torch torchvision kagglehub matplotlib numpy pillow tqdm nltk
```

Not: `nltk` BLEU hesaplaması için, `kagglehub` veri setini indirmek için gereklidir. Kaggle verisini indirmek için Kaggle hesabı/kimlik bilgileri gerekebilir. GPU (CUDA) önerilir, yoksa CPU kullanılır.

## Kullanım

1. `Image_Captioning.ipynb` dosyasını Jupyter, Google Colab veya Kaggle'da açın.
2. Hücreleri sırayla çalıştırın. Veri indirme, vocabulary oluşturma, eğitim ve checkpoint kaydı otomatik yapılır.
3. Eğitilmiş modelle kendi görüntünüz için caption üretin:

```python
YOUR_IMAGE_PATH = "playing.jpg"

trained_model, loaded_vocab = load_trained_model("best_checkpoint.pth")
caption = generate_caption(YOUR_IMAGE_PATH, trained_model, loaded_vocab)
print(caption)

# Attention haritalarını görmek için
visualize_attention(YOUR_IMAGE_PATH, trained_model, loaded_vocab)
```

## Üretilen Dosyalar

| Dosya | Açıklama |
|---|---|
| `vocab.pkl` | Eğitim kümesinden oluşturulan `Vocabulary` nesnesi |
| `best_checkpoint.pth` | En düşük doğrulama kaybına sahip model (epoch, optimizer durumu dahil) |
| `final_model.pth` | 20. epoch sonundaki model ağırlıkları |
| `baseline_checkpoint.pth` | Varsa, önceki çalıştırmadan yedeklenen eski checkpoint |

## Notebook Yapısı

1. Kurulum ve importlar
2. Hiperparametreler ve cihaz (CPU/GPU) seçimi
3. Veri setinin indirilmesi ve doğrulanması
4. `Vocabulary` sınıfı, caption parse etme, train/val ayrımı
5. `Dataset`, `collate_fn` (padding) ve `DataLoader`
6. Model: `AttentionEncoder`, `Attention`, `AttentionDecoder`, `ImageCaptioningModel`
7. Eğitim ve doğrulama döngüsü, checkpoint kaydı
8. Loss grafikleri
9. Çıkarım (greedy / beam search) ve örnek tahminler
10. BLEU değerlendirmesi
11. Attention görselleştirmesi

## Bilinen Sınırlamalar ve Geliştirme Fikirleri

- Model sık görülen sahne ve kalıplara yönelebilir. Greedy arama `unk` token'ını engellemediği için çıktıda `unk` görülebilir (beam search ve attention görselleştirmesi engeller).
- Ayrı bir test kümesi yoktur: checkpoint seçimi ve BLEU ölçümü aynı doğrulama kümesi üzerinde yapılmıştır.
- Doğrulama kaybı 13. epoch sonrası iyileşmemektedir. Erken durdurma (early stopping), learning rate scheduler veya daha güçlü veri artırma (augmentation) denenebilir.
- ResNet-50'nin son blokları fine-tune edilebilir.
- Daha büyük veri setleri (ör. MS COCO) veya Transformer tabanlı decoder ile sonuçlar iyileştirilebilir.
- Değerlendirme yalnızca BLEU ile yapılmıştır. METEOR, CIDEr ve ROUGE-L gibi metrikler eklenebilir.
- `vocab.pkl` `pickle` ile saklandığı için yalnızca güvendiğiniz kaynaklardan yüklemelisiniz.

## Referanslar

- Xu et al., *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*, 2015
- Vinyals et al., *Show and Tell: A Neural Image Caption Generator*, 2015
- He et al., *Deep Residual Learning for Image Recognition*, 2016
