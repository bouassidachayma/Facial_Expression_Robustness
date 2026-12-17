import cv2
import numpy as np
from augmentation import apply_transformations

# Create a temporary test image
image = np.random.randint(
    0, 256,
    (224, 224, 3),
    dtype=np.uint8
)

# Apply transformations
results = apply_transformations(image)

# Display results
for name, transformed_image in results.items():

    print(
        name,
        "Shape:", transformed_image.shape,
        "Data type:", transformed_image.dtype
    )

    cv2.imshow(name, transformed_image)

cv2.waitKey(0)
cv2.destroyAllWindows()