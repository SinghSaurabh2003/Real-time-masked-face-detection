1. CASIA dataset is downloaded
2. It is sanitised i.e. images which are not belonging to a person's folder are weeded out. This is done by checking the Euclidean distance between each image. The image whose distance is larger than average is transferred to a different folder.
3. The sanitised CASIA dataset is face aligned using MTCNN. We use a dynamic margin for every photo to ensure that ears and forehead are not cut out.
4. The dataset of sanitised, aligned photos is processed to create a new dataset of corresponding masked, sanitised, aligned photos. 
5. The mask dataset testing folder shows a few photos. A complete dataset is created under CASIA-mask-dataset
6. The model is then trained on these photos using Adam optimizer. See the Training skills folder for this.
7. Later the model was further trained by enhancing the dataset by enhancing brightness, adding noise, rotating image, etc. to increase the model's accuracy.
8. Now, you can add your photos to the Sufiyan photos folder under a folder of your name. Firstly, run the photos under the MTCNN program to align the photos. We have added the mask overlay in the script present in the Training skills - 2 folder directly. This will have the model learn the person's name even if the person is wearing a mask.
9. Finally, the script is using Python and OpenCV. When you are recognised, your face is bounded in a green box with your name displayed above the box. If not recognised, your face is bound by a red box with Unknown written above it.