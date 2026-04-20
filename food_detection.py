import os
import cv2
import torch
import random
import argparse
import torchvision
import numpy as np
import matplotlib
matplotlib.use("Agg")        
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pathlib import Path
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

#food mapping
CLASS_NAMES = {
    1: "rice", 2: "eels_on_rice", 3: "pilaf", 4: "chicken_rice",
    5: "beef_curry", 6: "sushi", 7: "chicken_nanban", 8: "buttered_rice",
    9: "croquette_rice", 10: "white_rice", 11: "rice_ball", 12: "plain_bread",
    13: "butter_bread", 14: "sandwiches", 15: "food_pan", 16: "udon_noodle",
    17: "tempura_udon", 18: "kitsune_udon", 19: "meat_udon", 20: "ramen_noodle",
    21: "tsukemen", 22: "miso_soup_ramen", 23: "soba_noodle", 24: "zaru_soba",
    25: "spaghetti", 26: "Bolognese_sauce_pasta", 27: "carbonara_spaghetti",
    28: "peperoncino_pasta", 29: "Japanese_style_pasta", 30: "pizza",
    31: "toast", 32: "French_toast", 33: "croissant", 34: "bagel",
    35: "hamburger", 36: "cheeseburger", 37: "egg_sandwich", 38: "corn_dog",
    39: "hot_dog", 40: "takoyaki", 41: "fried_chicken", 42: "chicken_grill",
    43: "chicken_steak", 44: "beef_steak", 45: "pork_steak", 46: "grilled_fish",
    47: "saury", 48: "yellowtail", 49: "sashimi", 50: "tuna_sashimi",
    51: "tempura", 52: "shrimp_tempura", 53: "kakiage", 54: "tonkatsu",
    55: "fried_fish", 56: "fried_prawn", 57: "kushikatsu", 58: "croquette",
    59: "hamburger_steak", 60: "meatballs", 61: "gyoza", 62: "spring_roll",
    63: "dumplings", 64: "pot_stickers", 65: "tofu", 66: "fried_tofu",
    67: "stewed_tofu", 68: "omelette", 69: "tamagoyaki", 70: "hot_spring_egg",
    71: "boiled_egg", 72: "fried_egg", 73: "scrambled_egg", 74: "sukiyaki",
    75: "shabu_shabu", 76: "oden", 77: "stew", 78: "pot_au_feu",
    79: "beef_stew", 80: "hayashi_rice", 81: "nikujaga", 82: "Japanese_curry",
    83: "soup_curry", 84: "curry_udon", 85: "dry_curry", 86: "gratin",
    87: "doria", 88: "macaroni_gratin", 89: "lasagna", 90: "paella",
    91: "bibimbap", 92: "Korean_noodles", 93: "Korean_fried_chicken",
    94: "Chinese_fried_rice", 95: "chahan", 96: "mapo_tofu",
    97: "Chinese_steamed_egg", 98: "dim_sum", 99: "pork_bun", 100: "spring_roll_Chinese",
    101: "fried_rice", 102: "natto", 103: "miso_soup", 104: "chawanmushi",
    105: "ochazuke", 106: "zosui", 107: "onigiri", 108: "karaage",
    109: "yakitori", 110: "motsunabe", 111: "chankonabe", 112: "yosenabe",
    113: "kimchi_nabe", 114: "miso_nabe", 115: "Thai_noodles",
    116: "pad_thai", 117: "green_curry", 118: "massaman_curry",
    119: "tom_yum_soup", 120: "Vietnamese_pho", 121: "spring_rolls_Vietnamese",
    122: "banh_mi", 123: "Spaghetti_napolitan", 124: "taco", 125: "burrito",
    126: "nachos", 127: "quesadilla", 128: "paella_seafood",
    129: "Indian_curry", 130: "naan", 131: "samosa", 132: "biryani",
    133: "tandoori_chicken", 134: "falafel", 135: "hummus", 136: "shawarma",
    137: "kebab", 138: "fish_and_chips", 139: "beef_pie", 140: "sausages",
    141: "black_pudding", 142: "BLT_sandwich", 143: "club_sandwich",
    144: "cheese_sandwich", 145: "tuna_salad_sandwich", 146: "egg_salad_sandwich",
    147: "grilled_cheese", 148: "french_onion_soup", 149: "ratatouille",
    150: "quiche", 151: "crepes", 152: "waffles", 153: "pancakes",
    154: "French_fries", 155: "onion_rings", 156: "potato_skins",
    157: "mashed_potatoes", 158: "roasted_potatoes", 159: "baked_potato",
    160: "caesar_salad", 161: "Greek_salad", 162: "caprese_salad",
    163: "coleslaw", 164: "waldorf_salad", 165: "Cobb_salad",
    166: "chef_salad", 167: "edamame", 168: "corn", 169: "steamed_vegetables",
    170: "roasted_vegetables", 171: "stir_fried_vegetables", 172: "salad",
    173: "fruit_salad", 174: "apple", 175: "banana", 176: "orange",
    177: "watermelon", 178: "grapes", 179: "strawberries", 180: "blueberries",
    181: "peach", 182: "pear", 183: "mango", 184: "pineapple",
    185: "kiwi", 186: "lemon", 187: "lime", 188: "cherry",
    189: "plum", 190: "melon", 191: "yogurt", 192: "cheese",
    193: "milk", 194: "butter", 195: "cream", 196: "ice_cream",
    197: "pudding", 198: "jello", 199: "cheesecake", 200: "chocolate_cake",
    201: "vanilla_cake", 202: "strawberry_shortcake", 203: "tiramisu",
    204: "brownie", 205: "cookie", 206: "donut", 207: "muffin",
    208: "cupcake", 209: "eclair", 210: "macaron", 211: "churros",
    212: "baklava", 213: "crepe_sweet", 214: "waffle_sweet",
    215: "pancake_sweet", 216: "Japanese_cake", 217: "mochi",
    218: "daifuku", 219: "anmitsu", 220: "parfait", 221: "soft_cream",
    222: "kakigori", 223: "taiyaki", 224: "dorayaki", 225: "monaka",
    226: "ohagi", 227: "wagashi", 228: "castella", 229: "yokan",
    230: "zenzai", 231: "mitarashi_dango", 232: "chocolate", 233: "candy",
    234: "gummy", 235: "chips", 236: "popcorn", 237: "pretzel",
    238: "crackers", 239: "nuts", 240: "dried_fruit", 241: "granola",
    242: "cereal", 243: "oatmeal", 244: "smoothie", 245: "juice",
    246: "coffee", 247: "tea", 248: "green_tea", 249: "matcha",
    250: "bubble_tea", 251: "lemonade", 252: "soda", 253: "beer",
    254: "wine", 255: "cocktail", 256: "sake",
}


KCAL_PER_100G = {
    1: 168,   # rice (cooked)
    2: 200,   # eels on rice
    3: 180,   # pilaf
    4: 170,   # chicken rice
    5: 150,   # beef curry
    6: 145,   # sushi (mixed)
    7: 220,   # chicken nanban
    8: 210,   # buttered rice
    9: 230,   # croquette rice
    10: 168,  # white rice
    11: 185,  # rice ball
    12: 265,  # plain bread
    13: 290,  # butter bread
    14: 230,  # sandwiches
    15: 200,  # food pan (default)
    16: 100,  # udon
    17: 120,  # tempura udon
    18: 115,  # kitsune udon
    19: 130,  # meat udon
    20: 160,  # ramen
    21: 155,  # tsukemen
    22: 170,  # miso soup ramen
    23: 99,   # soba
    24: 95,   # zaru soba
    25: 155,  # spaghetti
    26: 165,  # bolognese
    27: 200,  # carbonara
    28: 145,  # peperoncino
    29: 160,  # Japanese pasta
    30: 266,  # pizza
    31: 264,  # toast
    32: 226,  # French toast
    33: 406,  # croissant
    34: 257,  # bagel
    35: 295,  # hamburger
    36: 310,  # cheeseburger
    37: 220,  # egg sandwich
    38: 280,  # corn dog
    39: 290,  # hot dog
    40: 220,  # takoyaki
    41: 240,  # fried chicken
    42: 180,  # chicken grill
    43: 190,  # chicken steak
    44: 250,  # beef steak
    45: 240,  # pork steak
    46: 140,  # grilled fish
    47: 165,  # saury
    48: 250,  # yellowtail
    49: 130,  # sashimi
    50: 132,  # tuna sashimi
    51: 220,  # tempura
    52: 190,  # shrimp tempura
    53: 200,  # kakiage
    54: 290,  # tonkatsu
    55: 240,  # fried fish
    56: 260,  # fried prawn
    57: 270,  # kushikatsu
    58: 217,  # croquette
    59: 230,  # hamburger steak
    60: 210,  # meatballs
    61: 200,  # gyoza
    62: 185,  # spring roll
    63: 195,  # dumplings
    64: 205,  # pot stickers
    65: 56,   # tofu
    66: 150,  # fried tofu
    67: 70,   # stewed tofu
    68: 160,  # omelette
    69: 150,  # tamagoyaki
    70: 80,   # hot spring egg
    71: 78,   # boiled egg
    72: 196,  # fried egg
    73: 149,  # scrambled egg
    74: 180,  # sukiyaki
    75: 150,  # shabu shabu
    76: 50,   # oden
    77: 100,  # stew
    78: 120,  # pot au feu
    79: 130,  # beef stew
    80: 190,  # hayashi rice
    81: 140,  # nikujaga
    82: 150,  # Japanese curry
    83: 110,  # soup curry
    84: 120,  # curry udon
    85: 180,  # dry curry
    86: 170,  # gratin
    87: 175,  # doria
    88: 180,  # macaroni gratin
    89: 165,  # lasagna
    90: 200,  # paella
    91: 185,  # bibimbap
    92: 155,  # Korean noodles
    93: 245,  # Korean fried chicken
    94: 200,  # Chinese fried rice
    95: 190,  # chahan
    96: 90,   # mapo tofu
    97: 80,   # Chinese steamed egg
    98: 220,  # dim sum
    99: 230,  # pork bun
    100: 185, # spring roll Chinese
    101: 200, # fried rice
    102: 212, # natto
    103: 40,  # miso soup
    104: 65,  # chawanmushi
    105: 70,  # ochazuke
    106: 75,  # zosui
    107: 185, # onigiri
    108: 240, # karaage
    109: 165, # yakitori
    110: 100, # motsunabe
    111: 130, # chankonabe
    112: 90,  # yosenabe
    113: 95,  # kimchi nabe
    114: 85,  # miso nabe
    115: 105, # Thai noodles
    116: 130, # pad thai
    117: 100, # green curry
    118: 120, # massaman curry
    119: 40,  # tom yum soup
    120: 95,  # Vietnamese pho
    121: 150, # spring rolls Vietnamese
    122: 250, # banh mi
    123: 160, # napolitan
    124: 218, # taco
    125: 200, # burrito
    126: 490, # nachos
    127: 300, # quesadilla
    128: 190, # seafood paella
    129: 150, # Indian curry
    130: 310, # naan
    131: 262, # samosa
    132: 230, # biryani
    133: 165, # tandoori chicken
    134: 330, # falafel
    135: 177, # hummus
    136: 230, # shawarma
    137: 220, # kebab
    138: 290, # fish and chips
    139: 260, # beef pie
    140: 330, # sausages
    141: 379, # black pudding
    142: 280, # BLT
    143: 270, # club sandwich
    144: 290, # cheese sandwich
    145: 240, # tuna salad sandwich
    146: 230, # egg salad sandwich
    147: 350, # grilled cheese
    148: 60,  # French onion soup
    149: 83,  # ratatouille
    150: 220, # quiche
    151: 200, # crepes
    152: 310, # waffles
    153: 227, # pancakes
    154: 312, # French fries
    155: 275, # onion rings
    156: 210, # potato skins
    157: 113, # mashed potatoes
    158: 130, # roasted potatoes
    159: 160, # baked potato
    160: 90,  # caesar salad
    161: 100, # Greek salad
    162: 80,  # caprese
    163: 120, # coleslaw
    164: 150, # waldorf
    165: 140, # Cobb salad
    166: 160, # chef salad
    167: 122, # edamame
    168: 96,  # corn
    169: 40,  # steamed vegetables
    170: 60,  # roasted vegetables
    171: 80,  # stir fried vegetables
    172: 25,  # salad
    173: 55,  # fruit salad
    174: 52,  # apple
    175: 89,  # banana
    176: 47,  # orange
    177: 30,  # watermelon
    178: 67,  # grapes
    179: 32,  # strawberries
    180: 57,  # blueberries
    181: 39,  # peach
    182: 57,  # pear
    183: 60,  # mango
    184: 50,  # pineapple
    185: 61,  # kiwi
    186: 29,  # lemon
    187: 30,  # lime
    188: 50,  # cherry
    189: 46,  # plum
    190: 34,  # melon
    191: 100, # yogurt (full-fat)
    192: 400, # cheese
    193: 61,  # milk
    194: 717, # butter
    195: 340, # cream
    196: 207, # ice cream
    197: 130, # pudding
    198: 80,  # jello
    199: 321, # cheesecake
    200: 371, # chocolate cake
    201: 350, # vanilla cake
    202: 320, # strawberry shortcake
    203: 280, # tiramisu
    204: 410, # brownie
    205: 480, # cookie
    206: 452, # donut
    207: 375, # muffin
    208: 365, # cupcake
    209: 262, # eclair
    210: 390, # macaron
    211: 370, # churros
    212: 428, # baklava
    213: 220, # crepe sweet
    214: 300, # waffle sweet
    215: 220, # pancake sweet
    216: 280, # Japanese cake
    217: 240, # mochi
    218: 245, # daifuku
    219: 170, # anmitsu
    220: 180, # parfait
    221: 150, # soft cream
    222: 110, # kakigori
    223: 210, # taiyaki
    224: 270, # dorayaki
    225: 230, # monaka
    226: 255, # ohagi
    227: 240, # wagashi
    228: 315, # castella
    229: 280, # yokan
    230: 160, # zenzai
    231: 225, # mitarashi dango
    232: 546, # chocolate
    233: 390, # candy
    234: 330, # gummy
    235: 547, # chips
    236: 375, # popcorn
    237: 380, # pretzel
    238: 420, # crackers
    239: 607, # nuts
    240: 280, # dried fruit
    241: 380, # granola
    242: 370, # cereal
    243: 71,  # oatmeal
    244: 60,  # smoothie
    245: 45,  # juice
    246: 5,   # coffee
    247: 2,   # tea
    248: 2,   # green tea
    249: 30,  # matcha
    250: 90,  # bubble tea
    251: 40,  # lemonade
    252: 40,  # soda
    253: 43,  # beer
    254: 85,  # wine
    255: 160, # cocktail
    256: 109, # sake
}
DEFAULT_KCAL = 200  

#random color for per class for bb
_rng = random.Random(42)
CLASS_COLORS = {
    cid: (
        _rng.randint(80, 255),
        _rng.randint(80, 255),
        _rng.randint(80, 255),
    )
    for cid in range(1, 257)
}



def estimate_calories(
    class_id: int,
    box: np.ndarray,
    img_w: int = 384,
    img_h: int = 384,
    plate_fraction: float = 0.35,   # fraction of frame a standard 26 cm plate occupies
    plate_area_cm2: float = 530.0,  # area of a 26 cm diameter plate
    avg_height_cm: float = 3.0,
    density_g_cm3: float = 0.9,
) -> tuple[float, float]:
 
    kcal_per_100g = KCAL_PER_100G.get(int(class_id), DEFAULT_KCAL)

    x1, y1, x2, y2 = box
    #bounding box alanı
    box_area_px  = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    frame_area_px = float(img_w) * float(img_h)

    #görüntünün ne kadarını kaplıyor
    area_ratio = box_area_px / frame_area_px          # 0–1
    frame_ref  = plate_fraction * frame_area_px       # px² a plate would occupy

    #gerçek dünyada alan tahmini
    food_area_cm2 = (box_area_px / frame_ref) * plate_area_cm2

    #ağırlık tahmini
    estimated_weight_g = food_area_cm2 * avg_height_cm * density_g_cm3

    calories = (estimated_weight_g / 100.0) * kcal_per_100g
    return round(calories, 1), round(estimated_weight_g, 1)



def load_class_names_from_file(dataset_path: str) -> dict[int, str]:
    cat_file = os.path.join(dataset_path, "category.txt")
    if not os.path.exists(cat_file):
        return CLASS_NAMES

    names = dict(CLASS_NAMES)
    with open(cat_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                try:
                    names[int(parts[0])] = parts[1]
                except ValueError:
                    pass
    return names


#read bb_info + bb plus label 
def load_annotations(dataset_path: str) -> dict:
  
    all_data: dict = {}
    skipped_dir = skipped_box = skipped_img = 0

    for class_folder in sorted(os.listdir(dataset_path)):
        class_path = os.path.join(dataset_path, class_folder)
        if not os.path.isdir(class_path):
            continue
        try:
            class_id = int(class_folder)
        except ValueError:
            skipped_dir += 1
            continue

        txt_path = os.path.join(class_path, "bb_info.txt")
        if not os.path.exists(txt_path):
            continue

        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts or not parts[0].isdigit():
                    continue
                if len(parts) < 5:
                    continue

                img_id = parts[0]
                try:
                    x1, y1, x2, y2 = map(int, parts[1:5])
                except ValueError:
                    skipped_box += 1
                    continue

                if x2 <= x1 or y2 <= y1:
                    skipped_box += 1
                    continue

                img_path = os.path.join(class_path, img_id + ".jpg")
                if not os.path.exists(img_path):
                    skipped_img += 1
                    continue

                # Verify image is readable (fast header check)
                img_check = cv2.imread(img_path)
                if img_check is None:
                    skipped_img += 1
                    continue

                if img_path not in all_data:
                    all_data[img_path] = {"boxes": [], "labels": []}
                all_data[img_path]["boxes"].append([x1, y1, x2, y2])
                all_data[img_path]["labels"].append(class_id)

    print(
        f"Loaded {len(all_data):,} images  |  "
        f"skipped dirs={skipped_dir}  boxes={skipped_box}  imgs={skipped_img}"
    )
    return all_data


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class FoodDataset(Dataset):
    def __init__(self, data_dict: dict, img_size: int = 384, augment: bool = False):
        self.data    = list(data_dict.items())
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, target = self.data[idx]

        img = cv2.imread(img_path)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]

        #horizontal flip augmentation
        flip = self.augment and random.random() < 0.5
        if flip:
            img = img[:, ::-1, :].copy()

        img = cv2.resize(img, (self.img_size, self.img_size))
        scale_x = self.img_size / w
        scale_y = self.img_size / h

        valid_boxes, valid_labels = [], []
        for box, label in zip(target["boxes"], target["labels"]):
            x1, y1, x2, y2 = box
            x1 = np.clip(x1 * scale_x, 0, self.img_size - 1)
            x2 = np.clip(x2 * scale_x, 0, self.img_size - 1)
            y1 = np.clip(y1 * scale_y, 0, self.img_size - 1)
            y2 = np.clip(y2 * scale_y, 0, self.img_size - 1)

            if flip:
                x1, x2 = self.img_size - x2, self.img_size - x1

            if x2 <= x1 or y2 <= y1:
                continue
            valid_boxes.append([x1, y1, x2, y2])
            valid_labels.append(label)

        if len(valid_boxes) == 0:
            return None

        boxes   = torch.tensor(valid_boxes,  dtype=torch.float32)
        labels  = torch.tensor(valid_labels, dtype=torch.int64)
        areas   = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros(len(valid_labels), dtype=torch.int64)

        img_t = torch.tensor(img.copy(), dtype=torch.float32).permute(2, 0, 1) / 255.0
        img_t = (img_t - MEAN) / STD

        return img_t, {
            "boxes":   boxes,
            "labels":  labels,
            "area":    areas,
            "iscrowd": iscrowd,
        }


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return [], []
    return tuple(zip(*batch))


def split_data(data_dict: dict, train_ratio=0.7, val_ratio=0.15, seed=42):
    random.seed(seed)
    items = list(data_dict.items())
    random.shuffle(items)
    n = len(items)
    t = int(n * train_ratio)
    v = int(n * (train_ratio + val_ratio))
    return dict(items[:t]), dict(items[t:v]), dict(items[v:])



def build_model(num_classes: int, device: torch.device) -> torch.nn.Module:
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT",
        trainable_backbone_layers=3,   # fine-tune top 3 backbone layers
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    # Lower NMS / score thresholds for denser food scenes
    model.roi_heads.score_thresh  = 0.05
    model.roi_heads.nms_thresh    = 0.35
    model.roi_heads.detections_per_img = 30
    return model.to(device)



def train_one_epoch(model, optimizer, loader, device, epoch: int, scaler=None) -> float:
    model.train()
    total_loss, n_batches = 0.0, 0

    for images, targets in loader:
        if not images:
            continue

        images  = [i.to(device) for i in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        try:
            if scaler is not None:
                #gpu hızlandırma
                with torch.cuda.amp.autocast():
                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        except Exception as e:
            print(f"  [Epoch {epoch}] Batch skipped: {e}")
            continue

    avg = total_loss / max(n_batches, 1)
    print(f"  Epoch {epoch:>2}  loss={total_loss:.2f}  avg={avg:.4f}  batches={n_batches}")
    return avg


#draw bb
def draw_predictions_cv2(
    img_bgr: np.ndarray,
    boxes:   np.ndarray,
    scores:  np.ndarray,
    labels:  np.ndarray,
    class_names: dict,
    threshold: float = 0.4,
    img_size: int = 384,
) -> tuple[np.ndarray, list, float]:
   
    out = img_bgr.copy()
    total_kcal = 0.0
    legend = []

    for box, score, label in zip(boxes, scores, labels):
        if score < threshold:
            continue

        cid  = int(label)
        name = class_names.get(cid, f"cls_{cid}")
        kcal, weight = estimate_calories(cid, box, img_w=img_size, img_h=img_size)
        total_kcal  += kcal

        x1, y1, x2, y2 = map(int, box)
        color = CLASS_COLORS.get(cid, (0, 255, 0))
        color_bgr = (color[2], color[1], color[0])

        # Bounding box
        cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, 2)

        # Label background + text
        text  = f"{name}  {score:.2f}  ~{kcal:.0f} kcal"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1 - 4, th + 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty), color_bgr, -1)
        cv2.putText(out, text, (x1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        legend.append(f"{name}: ~{weight:.0f}g  {kcal:.0f} kcal")

    return out, legend, total_kcal


def annotate_and_save(
    img_path: str,
    model: torch.nn.Module,
    device: torch.device,
    class_names: dict,
    out_path: str = "prediction.jpg",
    threshold: float = 0.4,
    img_size: int = 384,
):
    
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"Cannot read image: {img_path}")
        return

    orig_h, orig_w = img_bgr.shape[:2]
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_res  = cv2.resize(img_rgb, (img_size, img_size))
    img_t    = torch.tensor(img_res, dtype=torch.float32).permute(2, 0, 1) / 255.0
    img_t    = (img_t - MEAN) / STD

    model.eval()
    with torch.no_grad():
        pred = model([img_t.to(device)])

    boxes  = pred[0]["boxes"].cpu().numpy()
    scores = pred[0]["scores"].cpu().numpy()
    labels = pred[0]["labels"].cpu().numpy()

    sx = orig_w / img_size
    sy = orig_h / img_size
    if len(boxes):
        boxes_orig = boxes * np.array([sx, sy, sx, sy])
    else:
        boxes_orig = boxes

    annotated, legend, total_kcal = draw_predictions_cv2(
        img_bgr, boxes_orig, scores, labels,
        class_names=class_names,
        threshold=threshold,
        img_size=orig_w,   # use orig width for calorie area calc
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 7),
                             gridspec_kw={"width_ratios": [3, 1]})

    axes[0].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Total estimated: {total_kcal:.0f} kcal", fontsize=14)
    axes[0].axis("off")

    axes[1].axis("off")
    if legend:
        legend_text = "\n".join(["Detected items:", "─" * 28] + legend
                                + ["─" * 28, f"TOTAL  {total_kcal:.0f} kcal"])
        axes[1].text(0.05, 0.95, legend_text,
                     transform=axes[1].transAxes,
                     fontsize=9, verticalalignment="top",
                     fontfamily="monospace",
                     bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))
    else:
        axes[1].text(0.5, 0.5, "No detections\nabove threshold",
                     transform=axes[1].transAxes, ha="center", va="center")

    plt.suptitle(Path(img_path).name, fontsize=11, color="grey")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_path}   |   total ≈ {total_kcal:.0f} kcal")
    return out_path



def visualize_dataset_sample(
    model, dataset, device, class_names,
    n_samples=6, threshold=0.4, img_size=384,
    out_path="grid_predictions.png",
):
    model.eval()
    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for ax, idx in zip(axes, indices):
        sample = dataset[idx]
        if sample is None:
            ax.axis("off")
            continue

        img_t, gt = sample
        with torch.no_grad():
            pred = model([img_t.to(device)])

        boxes  = pred[0]["boxes"].cpu().numpy()
        scores = pred[0]["scores"].cpu().numpy()
        labels = pred[0]["labels"].cpu().numpy()

        # Denormalise
        img_vis = (img_t.cpu().numpy() * STD.numpy() + MEAN.numpy()).transpose(1, 2, 0)
        img_vis = np.clip(img_vis, 0, 1)

        ax.imshow(img_vis)
        total_kcal = 0.0

        for box, score, label in zip(boxes, scores, labels):
            if score < threshold:
                continue
            cid  = int(label)
            kcal, _ = estimate_calories(cid, box, img_w=img_size, img_h=img_size)
            total_kcal += kcal
            name = class_names.get(cid, f"cls_{cid}")
            x1, y1, x2, y2 = box
            color = [c / 255 for c in CLASS_COLORS.get(cid, (0, 200, 0))]
            rect  = mpatches.FancyBboxPatch(
                (x1, y1), x2 - x1, y2 - y1,
                boxstyle="round,pad=2", linewidth=1.5,
                edgecolor=color, facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(x1, max(y1 - 5, 10),
                    f"{name}\n{score:.2f}|{kcal:.0f}kcal",
                    color="white", fontsize=6,
                    bbox=dict(facecolor=color, alpha=0.7, pad=1))

        ax.set_title(f"~{total_kcal:.0f} kcal", fontsize=10)
        ax.axis("off")

    plt.suptitle("Food Detection + Calorie Estimates", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Grid saved → {out_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="256/UECFOOD256")
    parser.add_argument("--epochs",  type=int, default=10)
    parser.add_argument("--batch",   type=int, default=2)
    parser.add_argument("--lr",      type=float, default=0.005)
    parser.add_argument("--img_size",type=int, default=384)
    parser.add_argument("--max_train", type=int, default=8000)
    parser.add_argument("--max_val",   type=int, default=2000)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--model_path",default="food_model.pth")
    parser.add_argument("--infer", action="store_true",
                        help="Skip training, load saved model and run inference")
    parser.add_argument("--img", default=None,
                        help="Path to a single image for inference")
    args = parser.parse_args()

    NUM_CLASSES = 257   # 256 food classes + background

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    amp_ok = device.type == "cuda"

    # Load class names (merge file + built-in)
    class_names = load_class_names_from_file(args.dataset)

    # ── INFERENCE ONLY on a single image ──────────────────────────────
    if args.img:
        model = build_model(NUM_CLASSES, device)
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        out = args.img.replace(".jpg", "_pred.jpg").replace(".png", "_pred.png")
        annotate_and_save(args.img, model, device, class_names,
                          out_path=out, threshold=args.threshold,
                          img_size=args.img_size)
        exit(0)

    print("Loading annotations …")
    data_dict = load_annotations(args.dataset)
    train_data, val_data, test_data = split_data(data_dict)
    train_data = dict(list(train_data.items())[:args.max_train])
    val_data   = dict(list(val_data.items())[:args.max_val])

    print(f"Train: {len(train_data):,}  Val: {len(val_data):,}  Test: {len(test_data):,}")

    train_ds = FoodDataset(train_data, img_size=args.img_size, augment=True)
    val_ds   = FoodDataset(val_data,   img_size=args.img_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=True,  collate_fn=collate_fn, num_workers=2,
                              pin_memory=amp_ok)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, collate_fn=collate_fn, num_workers=2)

    model = build_model(NUM_CLASSES, device)

    if args.infer and os.path.exists(args.model_path):
        print(f"Loading weights from {args.model_path} …")
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler    = torch.cuda.amp.GradScaler() if amp_ok else None

        loss_history = []
        for epoch in range(1, args.epochs + 1):
            avg = train_one_epoch(model, optimizer, train_loader, device, epoch, scaler)
            loss_history.append(avg)
            scheduler.step()

        # Save
        torch.save(model.state_dict(), args.model_path)
        print(f"Model saved → {args.model_path}")

        # Loss curve
        plt.figure(figsize=(7, 4))
        plt.plot(range(1, args.epochs + 1), loss_history, marker="o", color="steelblue")
        plt.xlabel("Epoch"); plt.ylabel("Avg Loss"); plt.title("Training Loss")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig("loss_curve.png", dpi=120)
        plt.close()
        print("Loss curve saved → loss_curve.png")

    visualize_dataset_sample(
        model, val_ds, device, class_names,
        n_samples=6, threshold=args.threshold,
        img_size=args.img_size, out_path="grid_predictions.png"
    )

    first_img_path = list(val_data.keys())[0]
    annotate_and_save(
        first_img_path, model, device, class_names,
        out_path="prediction.jpg",
        threshold=args.threshold,
        img_size=args.img_size,
    )
