# Helmet and mask detection

**Is this person wearing a helmet, a mask, both or neither?** A webcam model that answers in real time. The box around the face turns green only when both are on.

## How it works

1. OpenCV's pretrained face detector finds each face in the video frame.
2. A MobileNetV2 network, retrained on four classes, labels the face: both, helmet only, mask only, or none.
3. The label and confidence are drawn on the live video.

## Result

After 15 training passes, the model got 98.8% right on the validation images: 166 of 168.

![Training and validation accuracy and loss over 15 epochs](plot.png)

That score is likely to be optimistic. The validation set is small and comes from the same image collection as the training set, so expect lower accuracy on a real site with different lighting and camera angles.

## Run it

```bash
pip install tensorflow opencv-python imutils scikit-learn matplotlib pandas jupyter
```

1. Make a folder called `face_detector` and move `deploy.prototxt` and the `.caffemodel` file into it.
2. Open `helmet_and_mask_video.ipynb` and run every cell. Press `q` to stop the video.

The notebooks date from 2023 and use Windows paths. Newer versions of TensorFlow may not load the saved model without changes.

| File | What it does |
|---|---|
| `model_making.ipynb` | Trains the classifier. The image dataset is not included. |
| `helmet_and_mask_video.ipynb` | Runs the detector on a webcam |
| `helmet_and_mask_detector.model` | The trained model |

## What I would do next

- Test on video from a real site, with a separate set of images.
- Detect people as well as faces, so someone facing away is still checked.
- Report the results for each class. Missing a bare head matters more than a false alarm.

## Credits

A B.Tech project by Hitesh Panwar, 2023. It follows the well-known face mask detector approach from [PyImageSearch](https://pyimagesearch.com/2020/05/04/covid-19-face-mask-detector-with-opencv-keras-tensorflow-and-deep-learning/), extended from two classes to four.
