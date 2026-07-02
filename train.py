from tkinter import*
from tkinter import ttk
from PIL import Image,ImageTk
from tkinter import messagebox
import mysql.connector
import cv2 
import os
import numpy as np

class Train:
    def __init__(self,root):
        self.root=root
        self.root.geometry("1530x790+0+0")
        self.root.title("Face Recognization System")

        # Title label
        title_lbl=Label(self.root,text="TRAIN DATASET",font=("times new roman",35,"bold"),bg="white",fg="red")
        title_lbl.place(x=0,y=0,width=1530,height=45)

        img_top=Image.open(r"C:\Users\rishu\OneDrive\Desktop\facere\college_images\NITT-photos1.jpg")
        img_top=img_top.resize((1530,325),Image.LANCZOS)
        self.photoimg_top=ImageTk.PhotoImage(img_top)

        f_lbl=Label(self.root,image=self.photoimg_top)
        f_lbl.place(x=0,y=55,width=1530,height=325)

        # Train button
        b1_1=Button(self.root,text="TRAIN DATA",command=self.train_classifier,cursor="hand2",font=("times new roman",30,"bold"),bg="darkblue",fg="white")
        b1_1.place(x=0,y=380,width=1530,height=60)

        img_bottom=Image.open(r"C:\Users\rishu\OneDrive\Desktop\facere\college_images\nittphotos2.jpg")
        img_bottom=img_bottom.resize((1530,325),Image.LANCZOS)
        self.photoimg_bottom=ImageTk.PhotoImage(img_bottom)

        f_lbl=Label(self.root,image=self.photoimg_bottom)
        f_lbl.place(x=0,y=440,width=1530,height=325)


    def train_classifier(self, data_dir="data"):
        faces = []
        ids = []

        face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

        for folder_name in os.listdir(data_dir):
            folder_path = os.path.join(data_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue

            try:
                person_id = int(folder_name)
            except ValueError:
                continue  # Skip folders not named by numeric ID

            for image_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, image_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

                for (x, y, w, h) in faces_rect:
                    face = gray[y:y + h, x:x + w]
                    face = cv2.resize(face, (200, 200))  # Resize for uniformity
                    faces.append(face)
                    ids.append(person_id)

        if not faces:
            messagebox.showerror("Error", "No faces found in the dataset. Please check image paths and formats.")
            return

        ids = np.array(ids)

        clf = cv2.face.LBPHFaceRecognizer_create()
        clf.train(faces, ids)
        clf.write("classifier.xml")
        messagebox.showinfo("Result", "Training complete. Model saved as classifier.xml")


if __name__=="__main__":
    root=Tk()
    obj=Train(root)
    root.mainloop()
