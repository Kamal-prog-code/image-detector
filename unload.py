# convert_cifar_to_mtcnn.py
import os, pickle, numpy as np, argparse, cv2

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def unpickle(file):
    with open(file, "rb") as fo:
        return pickle.load(fo, encoding="bytes")

def save_imgs_and_ann(batch_path, out_img_dir, ann_fh):
    d = unpickle(batch_path)
    imgs  = d[b"data"].reshape(-1, 3, 32, 32)
    lbls  = d[b"labels"]
    names = d[b"filenames"]
    for i, (img, cls, fname) in enumerate(zip(imgs, lbls, names)):
        img = np.transpose(img, (1,2,0))
        out_name = f"{os.path.splitext(fname.decode())[0]}.jpg"
        cv2.imwrite(os.path.join(out_img_dir, out_name), img[:, :, ::-1])
        ann_line = f"{out_name} 0 0 31 31 {cls}\n"
        ann_fh.write(ann_line)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar_dir", required=True,
                    help="cifar-10-batches-py folder")
    ap.add_argument("--out_root", default="cifar_mtcnn")
    args = ap.parse_args()

    os.makedirs(f"{args.out_root}/images", exist_ok=True)
    ann_file = f"{args.out_root}/annotations.txt"
    with open(ann_file, "w") as ann_fh:
        for f in [f"data_batch_{i}" for i in range(1,6)] + ["test_batch"]:
            save_imgs_and_ann(os.path.join(args.cifar_dir, f),
                              f"{args.out_root}/images", ann_fh)
    print("Finished -> ", ann_file)
