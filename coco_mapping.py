"""
COCO Class Mapping Reference:
0:person  1:bicycle  2:car  3:motorcycle  4:airplane  5:bus  6:train  7:truck  8:boat
9:traffic light  10:fire hydrant  11:stop sign  12:parking meter  13:dog  14:cat
15:horse  16:sheep  17:cow  18:elephant  19:bear  20:zebra  21:giraffe  22:backpack
23:umbrella  24:handbag  25:tie  26:suitcase  27:frisbee  28:skis  29:snowboard
30:sports ball  31:kite  32:baseball bat  33:baseball glove  34:skateboard  35:surfboard
36:tennis racket  37:bottle  38:wine glass  39:cup  40:fork  41:spoon  42:bowl
43:banana  44:apple  45:sandwich  46:orange  47:broccoli  48:carrot  49:hot dog
50:pizza  51:donut  52:cake  53:chair  54:couch  55:potted plant  56:bed  57:dining table
58:toilet  59:door  60:ladder  61:window  62:desk  63:toilet  64:laptop  65:mouse
66:remote  67:keyboard  68:microwave  69:oven  70:toaster  71:sink  72:refrigerator
73:book  74:clock  75:vase  76:scissors  77:teddy bear  78:hair drier  79:toothbrush

Actually using 80 COCO classes total.
"""

# Better mapping based on detected classes
COCO_TO_CUSTOM_IMPROVED = {
    # Detected in data:
    0: 3,      # person → people (575)
    2: 2,      # car → table (nothing better) (1)
    3: 2,      # motorcycle → table (1)
    4: 2,      # airplane → table (1)
    5: 2,      # bus → table (1)
    6: 2,      # train → table (1)
    7: 2,      # truck → table (1)
    9: 4,      # traffic light → smartphone (16)
    12: 3,     # dog → people (3)
    13: 3,     # cat → people (4)
    25: 0,     # tie → wall (1)
    26: 4,     # handbag → smartphone (2)
    27: 4,     # tie → smartphone (4)
    28: 4,     # suitcase → smartphone (2)
    32: 4,     # sports ball → smartphone (1)
    39: 6,     # bottle → water purifier (116) ✓
    40: 6,     # wine glass → water purifier (8) ✓
    41: 6,     # cup → water purifier (11) ✓
    42: 6,     # fork → water purifier (1)
    45: 6,     # bowl → water purifier (23)
    46: 4,     # banana → smartphone (1)
    47: 4,     # apple → smartphone (4)
    49: 4,     # orange → smartphone (27)
    53: 4,     # keyboard → smartphone (1)
    54: 4,     # mouse → smartphone (4)
    56: 1,     # chair → chair (211) ✓
    57: 2,     # couch → table (3)
    58: 0,     # potted plant → wall (53)
    59: 2,     # bed → table (2)
    60: 2,     # dining table → table (32) ✓
    61: 7,     # toilet → refrigerator (3)
    62: 9,     # tv/monitor → television (23) ✓
    63: 5,     # laptop → Laptop (41) ✓
    64: 4,     # mouse (again) → smartphone (1)
    65: 4,     # remote → smartphone (5)
    66: 4,     # keyboard (again) → smartphone (6)
    67: 8,     # microwave → washing machine (64) ✓
    68: 8,     # oven → washing machine (6)
    69: 8,     # toaster → washing machine (6)
    70: 7,     # sink → refrigerator (1)
    71: 7,     # refrigerator → refrigerator (1)
    72: 4,     # book → smartphone (55)
    73: 4,     # clock → smartphone (3)
    74: 4,     # vase → smartphone (6)
    75: 4,     # scissors → smartphone (36)
    76: 3,     # teddy bear → people (2)
}

print("✅ Enhanced COCO to Custom Class Mapping Created")
print("\nMapping Summary:")
mapping_counts = {}
for coco, custom in COCO_TO_CUSTOM_IMPROVED.items():
    custom_names = ["wall", "chair", "table", "people", "smartphone", "Laptop", 
                    "water purifier", "refrigerator", "washing machine", "television"]
    if custom not in mapping_counts:
        mapping_counts[custom] = 0
    mapping_counts[custom] += 1

for cls_idx in range(10):
    custom_names = ["wall", "chair", "table", "people", "smartphone", "Laptop", 
                    "water purifier", "refrigerator", "washing machine", "television"]
    count = mapping_counts.get(cls_idx, 0)
    print(f"  {cls_idx}: {custom_names[cls_idx]:20s} ← {count} source COCO classes")
