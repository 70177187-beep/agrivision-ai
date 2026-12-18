# Explainable AI

Grad-CAM takes gradients of the selected class logit with respect to the final MobileNet feature maps. It averages the gradients spatially, weights the maps by their channel gradients, rectifies the sum, and resizes the normalized result to match the leaf photo. The backend checks score agreement with ONNX before returning the visualization.

The result shows regions that influenced the model. It cannot mark infected tissue precisely or estimate disease severity. The results page displays the original alongside a heatmap or overlay and provides adjustable opacity and a heatmap download.

