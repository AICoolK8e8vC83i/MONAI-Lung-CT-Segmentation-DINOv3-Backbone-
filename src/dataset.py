def retrive_images(data_dir):
    import os
    images = []
    for dirpath, dirnames, filenames in os.walk(data_dir):
        for filename in filenames:
            if filename.endswith('.png') or filename.endswith('.jpg') or filename.endswith('.jpeg'):
                images.append(os.path.join(dirpath, filename))
    return images