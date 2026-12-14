# Camera groups: satellite and SUMO maps

Five ambulance-demo routes from `perception/docs/camera_groups.yaml`. Each route ends at a hospital and has one BMA camera per junction, numbered 1..n in route order. Built by `scripts/group_maps.py`.

| group | hospital | length | cameras | largest gap | status |
|---|---|---|---|---|---|
| [rajavithi](#rajavithi) | Rajavithi Hospital | 3,511 m | 9 | 591 m | ready |
| [huachiew](#huachiew) | Hua Chiew Hospital | 3,220 m | 8 | 708 m | recording |
| [chulalongkorn](#chulalongkorn) | King Chulalongkorn Memorial Hospital | 2,508 m | 6 | 548 m | recording |
| [charoenkrung](#charoenkrung) | Charoenkrung Pracharak Hospital | 3,569 m | 8 | 677 m | ready |
| [ramathibodi](#ramathibodi) | Ramathibodi Hospital | 4,445 m | 12 | 734 m | ready |

- **status:** `recording` = recorded (2026-10-18 to 2026-10-19); `ready` = reviewed, not recorded.
- **Maps:** A = route start, H = hospital, numbered circles = cameras (red = recording, amber = ready). A circle moved off its spot to avoid an overlap has a leader line to a dot at the true position.
- **Names:** Thai names from the YAML; English names from BMA's list (`perception/data/cameras/all.csv`, not included in this repo), `–` where BMA has none. † marks an English name that names a different place than the Thai one (as BMA lists it).
- **Images are local only.** `data/` is gitignored: Esri imagery terms (no redistribution), and PDPA for camera frames. Rebuild them (Esri tiles and OSM are cached in `data/sat/` and `sumo/groups/`):
  ```
  python scripts/group_maps.py --group all          # or --group <name>; --refetch to download again
  ```
  Overview of all routes: `data/groups/all_groups_sat.png`.
- **SUMO:** `sumo/groups/<group>/` holds `<group>.osm.xml` (Overpass, route bbox + 250 m), `<group>.net.xml` (netconvert `--lefthand`, same options as `fetch_osm.py`), `<group>.poi.xml` (POIs `cam_<id>`, `start`, `hospital`, each with a `label` param `n · id · Thai name`; route polyline `route`) and `<group>.sumocfg`. `sumo/groups/view.xml` makes sumo-gui label each POI with its short `gui_label` param (`n · id`), since sumo-gui's font has no Thai glyphs. The networks are derived from OpenStreetMap, © OpenStreetMap contributors, under the ODbL.
- Rendered with matplotlib, font Noto Sans + Noto Sans Thai.

## rajavithi

Nakhon Sawan Rd footbridge west of Nang Loeng → via Phitsanulok, Yommarat, Phetchaburi (Urupong), Phaya Thai → **Rajavithi Hospital** (โรงพยาบาลราชวิถี) · 3,511 m · largest gap 591 m · **ready**

| # | id | Thai name | English name | m from start |
|---|---|---|---|---|
| 1 | 248 | TF2-DS-V44 สะพานลอยหน้า มหาวิทยาลัยเทคโนโลยีราชมงคลพระนคร ปากซอยนครสวรรค์ 12 ถนนนครสวรรค์ | Footbridge in front of Rajamangala University of Technology Phra Nakhon Entrance to Soi Nakhon Sawan on Nakhon Sawan Road | 16 |
| 2 | 1530 | แยกนางเลิ้ง | – | 165 |
| 3 | 997 | สะพานลอยใกล้ห้องอาหารราชตฤณมัยสมาคม ปากซอยพิษณุโลก 1 ถนนพิษณุโลก | Footbridge near Royal Turf Club of Thailand under the Royal Patronage on Phitsanulok Road | 352 |
| 4 | 1369 | แยกยมราช | Yommarat Intersection | 913 |
| 5 | 1194 | แยกอุรุพงษ์ ถนนเพชรบุรี ขาเข้า | – | 1,190 |
| 6 | 1446 | สะพานลอยหน้า ม.ราชภัฏวไลยอลงกรณ์ ใกล้ซอยเพชรบุรี 5 ถนนเพชรบุรี | – | 1,760 |
| 7 | 1602 | ทางแยกราชเทวี | – | 2,179 |
| 8 | 1598 | ทางแยกพญาไท | – | 2,770 |
| 9 | 1434 | สะพานลอยใกล้ซอยรางน้ำ ถนนพญาไท | – | 3,226 |

- Open in SUMO (from `map/`): `sumo-gui -c sumo/groups/rajavithi/rajavithi.sumocfg`
- Images (local only, gitignored): `data/groups/rajavithi_sat.png`, `data/groups/rajavithi_sumo.png`
- SUMO check: every camera is within 7 m of a lane (furthest: 1369). Every route vertex is within 15 m of a lane.

## huachiew

Phan Phiphop Lila bridge junction (Sanam Luang NE corner) → via Ratchadamnoen Klang, Phan Fa, Nakhon Sawan, Chakkraphatdi Phong (Lan Luang, Narit Damrat bridge), Maen Si, Bamrung Mueang → **Hua Chiew Hospital** (โรงพยาบาลหัวเฉียว) · 3,220 m · largest gap 708 m · **recording**

| # | id | Thai name | English name | m from start |
|---|---|---|---|---|
| 1 | 1768 | แยกผ่านพิภพ | – | 38 |
| 2 | 1506 | แยกคอกวัว | – | 505 |
| 3 | 1650 | TF-PN-03 ป้อมมหากาฬ | – | 1,213 |
| 4 | 1159 | ทางแยกผ่านฟ้า | – | 1,363 |
| 5 | 1782 | ทางแยกหลานหลวง | – | 1,941 |
| 6 | 1039 | ใกล้สะพานนริศดำรัส คลองมหานาค ถนนจักรพรรดิพงษ์ | Near the police box on Rama 4 Road (Inbound) † | 2,115 |
| 7 | 1589 | แยกแม้นศรี | – | 2,442 |
| 8 | 1439 | หน้าปากซอยแม้นศรี 2 | – | 2,688 |

- Open in SUMO (from `map/`): `sumo-gui -c sumo/groups/huachiew/huachiew.sumocfg`
- Images (local only, gitignored): `data/groups/huachiew_sat.png`, `data/groups/huachiew_sumo.png`
- SUMO check: every camera is within 5 m of a lane (furthest: 1589). Every route vertex is within 15 m of a lane.

## chulalongkorn

Hua Lamphong junction → via at-grade Rama IV (Mahanakhon, Saphan Lueang, Sam Yan), Henri Dunant → **King Chulalongkorn Memorial Hospital** (โรงพยาบาลจุฬาลงกรณ์) · 2,508 m · largest gap 548 m · **recording**

| # | id | Thai name | English name | m from start |
|---|---|---|---|---|
| 1 | 1658 | TF-PT-04 แยกหัวลำโพง | – | 0 |
| 2 | 1436 | ใกล้ ธ.ทหารไทย สาขาสะพานเหลือง | – | 343 |
| 3 | 1131 | แยกสะพานเหลือง ด้านถนนพระรามที่ 4 | – | 598 |
| 4 | 1794 | แถวถนนพระรามที่ 4/5 | – | 1,009 |
| 5 | 432 | ทางแยกสามย่าน | Pathum Wan Intersection † | 1,490 |
| 6 | 1582 | ทางแยกอังรีดูนังค์ | – | 2,038 |

- Open in SUMO (from `map/`): `sumo-gui -c sumo/groups/chulalongkorn/chulalongkorn.sumocfg`
- Images (local only, gitignored): `data/groups/chulalongkorn_sat.png`, `data/groups/chulalongkorn_sumo.png`
- SUMO check: every camera is within 2 m of a lane (furthest: 1436). Every route vertex is within 15 m of a lane.

## charoenkrung

Chan Rd under the Chan Expressway (Chan x Charoen Rat) → via Chan Rd, Trok Chan (use the slip lane: the drawn left turn is banned in OSM), Charoen Krung, Thanon Tok, Soi Charoen Krung 109 → **Charoenkrung Pracharak Hospital** (โรงพยาบาลเจริญกรุงประชารักษ์) · 3,569 m · largest gap 677 m · **ready**

| # | id | Thai name | English name | m from start |
|---|---|---|---|---|
| 1 | 94 | แยกใต้ทางด่วนจันทน์ ด้านถนนจันทน์ | Intersection under Chan Expy Near Smile Focus Dental Clinic | 51 |
| 2 | 208 | ใกล้ซอยจันทน์ 55 ถนนจันทน์ | Near Soi Chan 55 on Chan Road | 499 |
| 3 | 99 | แยกตรอกจันทน์ ด้านถนนจันทน์ | Trok Chan Intersection | 855 |
| 4 | 108 | ปากซอยเจริญกรุง 72/1 ถนนเจริญกรุง | Entrance to Soi Charoen Krung 72/1 on Charoen Krung Road | 1,372 |
| 5 | 109 | ปากซอยเจริญกรุง 85 ถนนเจริญกรุง | Entrance to Soi Charoen Krung 89 on Charoen Krung Road † | 1,709 |
| 6 | 1635 | ปากซอยเจริญกรุง 76 ถนนเจริญกรุง | – | 2,275 |
| 7 | 1088 | ปากซอยเจริญกรุง 76 ถนนเจริญกรุง | – | 2,279 |
| 8 | 100 | แยกถนนตก ด้านถนนเจริญกรุง | Near the police box on Rama 3 Road (outbound) † | 2,956 |

- Open in SUMO (from `map/`): `sumo-gui -c sumo/groups/charoenkrung/charoenkrung.sumocfg`
- Images (local only, gitignored): `data/groups/charoenkrung_sat.png`, `data/groups/charoenkrung_sumo.png`
- SUMO check: every camera is within 10 m of a lane (furthest: 208). Every route vertex is within 15 m of a lane.

## ramathibodi

Bang Krabue junction (Samsen x Amnuai Songkhram) → via Samsen, Nakhon Chai Si (Si Yan, Phichai, Ratchawat, Samsen-station level crossing), Kamphaeng Phet 5, Ratchawithi, Rama 6, U-turn, ER loop → **Ramathibodi Hospital** (โรงพยาบาลรามาธิบดี) · 4,445 m · largest gap 734 m · **ready**

| # | id | Thai name | English name | m from start |
|---|---|---|---|---|
| 1 | 1531 | แยกบางกระบือ | – | 0 |
| 2 | 1426 | หน้ากรมชลประทาน ถนนสามเสน | – | 361 |
| 3 | 1081 | แยกศรีย่าน | – | 530 |
| 4 | 1429 | เสาป้ายหน้าศรีย่านทันตแพทย์ เยื้องซอยศรีย่าน | – | 815 |
| 5 | 1358 | ตรงข้ามบริษัท กันกุล เอ็นจิเนียริ่ง จำกัด | – | 1,076 |
| 6 | 1460 | แยกพิชัย | – | 1,314 |
| 7 | 1534 | แยกราชวัตร | – | 1,850 |
| 8 | 354 | แยกนครไชยศรี | – | 2,576 |
| 9 | 1228 | แยกอุภัย | – | 3,310 |
| 10 | 947 | แยกตึกชัย | – | 3,575 |
| 11 | 1437 | สะพานลอยหน้าโรงพยาบาลรามาธิบดี | – | 3,903 |
| 12 | 1438 | สะพานลอยหน้าโรงพยาบาลรามาธิบดี | – | 3,953 |

- Open in SUMO (from `map/`): `sumo-gui -c sumo/groups/ramathibodi/ramathibodi.sumocfg`
- Images (local only, gitignored): `data/groups/ramathibodi_sat.png`, `data/groups/ramathibodi_sumo.png`
- SUMO check: every camera is within 10 m of a lane (furthest: 947). The route has no lane under it from about m 4,390 to m 4,446 (a road the net leaves out; `--keep-edges.by-vclass passenger` drops e.g. `highway=service`).
