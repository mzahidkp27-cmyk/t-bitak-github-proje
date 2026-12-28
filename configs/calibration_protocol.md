# MAGLY Gerçek Taş Kalibrasyon ve Deneysel Doğrulama Protokolü

`configs/physics_config.yaml` dosyasındaki `[ASSUMED / PHOTO-EST.]` etiketli değerler şu an **fotoğraftan ve tipik değerlerden tahmin edilmiş varsayımlardır** — deneysel olarak ölçülmüş gibi sunulmamalıdır.

Aşağıdaki 5 kısa ölçüm (toplam ~20 dakika) tamamlandığında, hem varsayım hem ölçüm ayrımı TÜBİTAK 2204-A raporuna bilimsel olarak şeffaf biçimde eklenebilir.

---

## 1. Taş Boyutları (Yarıçap / Çap) — Cetvel veya Kumpas
Her taşın en geniş ve en dar çapını ölçüp ortalamasını yarıçap (`r_i`) olarak kaydedin:

| Taş # | En (cm) | Boy (cm) | Ort. Yarıçap `r_i` (m) | Kütle `m_i` (g) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | ___ | ___ | ___ | ___ |
| 2 | ___ | ___ | ___ | ___ |
| 3 | ___ | ___ | ___ | ___ |
| 4 | ___ | ___ | ___ | ___ |
| 5 | ___ | ___ | ___ | ___ |
| **Ortalama** | ___ | ___ | `magnet_radius` | `magnet_mass` |

*En küçük / en büyük yarıçap → `radius_min`, `radius_max`.*

## 2. Taş Kütleleri — Hassas / Mutfak Terazisi
* Tüm taşları tek tek veya toplu tartıp ortalama kütleyi bulun (kg'a çevirin: `g / 1000`).
* Hacimsel ölçekleme varsayımını (`m_i ∝ r_i³`) test etmek için her taşta `m_i / r_i³` oranının yaklaşık sabit olup olmadığını kontrol edin.

## 3. Statik Sürtünme Katsayısı (`mu_static`) — Eğik Düzlem Deneyi
1. Oyunun oynandığı masayla aynı yüzeye sahip düz bir karton/tahta üzerine 1 taş koyun.
2. Tahtanın bir ucunu yavaşça kaldırın ve taşın **kaymaya başladığı açıyı (`α`)** telefon eğimölçer uygulamasıyla ölçün.
3. 5 tekrarın ortalamasını alın: **μ_s = tan(α)**. *(Örn. `α = 17°` → `μ_s ≈ 0.306`.)*
4. Kinetik sürtünme (`mu_kinetic`) için basit bir dinamik kayma deneyi yapılamıyorsa, raporda `μ_k ≈ (0.65–0.75) × μ_s` olarak **literatür varsayımı** şeklinde belirtin.

## 4. Kritik Yapışma Mesafesi (`d_crit`) ve Manyetik Sabit (`K_m`)
1. Düz masada iki orta boy taşı **uç uca (çekim yönünde)** birbirinden uzak konumda yerleştirin.
2. Birini sabit tutup diğerini cetvel boyunca çok yavaş yaklaştırın; hareketlenip yapıştığı **merkezden merkeze mesafeyi** 10 kez ölçün.
3. Ortalama ve standart sapmasını hesaplayın (`d_crit ± std`).
4. Simülatör otomatik olarak `K_m = (μ_s · m_0 · g · d_crit⁴) / 6` formülüyle manyetik sabiti hesaplar.

## 5. Dönme Davranışı ve Çok-Taşlı Doğrulama (10 Senaryo)
* İki taşı **T-diziliminde** (90° dik) koyup birinin dönmeye başladığı mesafeyi 5 kez ölçün — bu değer `rot_friction_scale` parametresini doğrulamakta kullanılır.
* En az 10 basit 2–4 taşlı dizilim kurup gerçek sonucu (`Patladı / Güvenli / Kaydı`) simülatör tahminiyle karşılaştırın.

---

## Raporda Zorunlu Şeffaflık Tablosu
| Parametre | Mevcut Değer | Durum |
| :--- | :---: | :--- |
| `gravity` | `9.81 m/s²` | Fiziksel sabit |
| `magnet_radius`, `radius_min/max` | `1.0 / 0.75–1.25 cm` | Varsayım (ölçüm bekleniyor) |
| `magnet_mass` | `12 g` | Varsayım (ölçüm bekleniyor) |
| `mu_static`, `mu_kinetic` | `0.30 / 0.20` | Varsayım (eğik düzlem deneyi bekleniyor) |
| `d_crit` | `4.2 cm` | Varsayım (10 tekrar cetvel ölçümü bekleniyor) |
| `rot_friction_scale` | `1.20` | Varsayım (T-dizilimi deneyi bekleniyor) |
| `arena_radius` | `15.0 cm` | Varsayım (ip çemberi ölçümü bekleniyor) |
