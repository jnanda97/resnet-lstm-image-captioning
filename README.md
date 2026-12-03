# Image Captioning with Transfer Learning

A class project and my first hands-on introduction to CNNs and image models. It trains a model that writes a short English caption for a photo.

## Approach

- **Dataset:** [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k), which has 8,091 images with 5 human captions each. The split is 6,000 train, 1,000 val and 1,091 test images, with a fixed seed.
- **Encoder:** ImageNet-pretrained ResNet-50 (transfer learning). Every layer is frozen except `layer4`, which is fine-tuned at a lower learning rate (1e-5).
- **Decoder:** an image-to-embedding projection followed by an LSTM that predicts the caption one word at a time. The learning rate is 1e-3.
- **Training:** cross-entropy loss with padding ignored, Adam, 10 epochs, and the checkpoint with the best validation loss kept.
- **Inference:** greedy decoding.

## Results

Test set (1,091 images), corpus BLEU against all 5 reference captions:

| BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
| ------ | ------ | ------ | ------ |
| 0.563  | 0.375  | 0.247  | 0.160  |

The captions are usually on topic but generic. For example, a kickboxing photo came out as "a group of people are standing on a street corner". The model has no attention mechanism and uses greedy decoding, so this is not unusual for this particular model.

## Files

- `Transfer_Learning_Project.ipynb`: the full pipeline, covering data loading, model, training, caption generation and BLEU evaluation. It was run on a Google Colab T4 GPU.
- `helpers.py`: caption cleaning, train/val/test split, vocabulary and encode/decode utilities.

## Running it

The notebook downloads the dataset with `kagglehub`. Install the dependencies with `pip install torch torchvision kagglehub nltk pillow`. A GPU is recommended, I used Google Colab for this. Trained weights are not included, so run the training cell first.

## Next steps

- Read more of the image captioning research literature:
  - [Show and Tell: A Neural Image Caption Generator](https://arxiv.org/abs/1411.4555) (Vinyals et al., Google, CVPR 2015). The CNN encoder and LSTM decoder approach this project is based on.
  - Add an attention mechanism and compare results
  - [Bottom-Up and Top-Down Attention for Image Captioning and Visual Question Answering](https://arxiv.org/abs/1707.07998) (Anderson et al., with Microsoft Research, CVPR 2018). Adds attention, so the decoder focuses on different objects in the image as it generates each word.
- Try beam search, attention and better evaluation metrics (METEOR, CIDEr).
