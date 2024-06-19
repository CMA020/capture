import torch
import matplotlib.offsetbox as offsetbox

import matplotlib.pyplot as plt

import numpy as np
from sklearn.manifold import TSNE
import os
from PIL import Image
import open_clip
# print(open_clip.list_models())
# print(open_clip.list_pretrained())
# model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='laion2b_s34b_b79k')
# V', 'laion400m_e32')

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
tokenizer = open_clip.get_tokenizer('ViT-B-32')
images_dir=os.path.expanduser("~/goal_class.v2i.folder/cluster")

all_features = list()

for fname in os.listdir(images_dir):
    try:
        fpath = os.path.join(images_dir, fname)
        image = preprocess(Image.open(fpath)).unsqueeze(0)

        with torch.no_grad(), torch.cuda.amp.autocast():
            image_features = model.encode_image(image)

            image_features /= image_features.norm(dim=-1, keepdim=True)
            all_features.append(image_features)
    except Exception as e:
        print(e)

torch.save(all_features, 'all_train_features.pt')

def imscatter(x, y, images, ax=None, zoom=1):
    if ax is None:
        ax = plt.gca()
    x, y = np.atleast_1d(x, y)
    artists = []
    for x0, y0, img0 in zip(x, y, images):
        im = offsetbox.OffsetImage(img0, zoom=zoom)
        ab = offsetbox.AnnotationBbox(im, (x0, y0), xycoords='data', frameon=False)
        artists.append(ax.add_artist(ab))
    ax.update_datalim(np.column_stack([x, y]))
    ax.autoscale()
    return artists

all_train_features = np.array(torch.load('all_train_features.pt')).squeeze(1)
# all_fail_features = torch.load('all_fail_features.pt')

train_images_dir = images_dir
# fail_images_dir = '/home/ubuntu/members/amar/projects/automate-cls-insights/open_door-fail'

all_train_images = [np.array(Image.open(os.path.join(train_images_dir, fname)).resize((64, 64))) for fname in os.listdir(train_images_dir)]
# all_fail_images = [np.array(Image.open(os.path.join(fail_images_dir, fname)).resize((64, 64))) for fname in os.listdir(fail_images_dir)]

# all_features = all_train_features + all_fail_features

# features = np.vstack([f.numpy() for f in all_features])
model = TSNE(n_components=2, random_state=0)
print(all_train_features.shape)

tsne_data = model.fit_transform(all_train_features)

plt.figure(figsize=(300, 300))

imscatter(tsne_data[:len(all_train_features), 0], tsne_data[:len(all_train_features), 1], all_train_images)
# imscatter(tsne_data[len(all_train_features):, 0], tsne_data[len(all_train_features):, 1], all_fail_images)

# plt.scatter(tsne_data[:len(all_train_features), 0], tsne_data[:len(all_train_features), 1], c='blue', label='Train Features')
# plt.scatter(tsne_data[len(all_train_features):, 0], tsne_data[len(all_train_features):, 1], c='red', label='Fail Features')
# plt.legend()

plt.savefig('tsne_plot.png', dpi=100)