import { app } from "../../scripts/app.js";

function getWidget(node, name) {
  return node?.widgets?.find((w) => w?.name === name);
}

function setWidget(node, name, value) {
  const widget = getWidget(node, name);
  if (!widget) return;
  widget.value = value;
}

function stemFromFilename(value) {
  const raw = String(value ?? "").trim();
  const justName = raw.split(/[\\/]/).pop() || "";
  const stem = justName.replace(/\.[^.]+$/, "").trim();
  return stem || "rebased_lora";
}

function applyCudaSpeedPreset(node) {
  setWidget(node, "output_mode", "standard");
  setWidget(node, "compute_device", "cuda");
  setWidget(node, "svd_mode", "auto");
  setWidget(node, "cuda_svd_driver", "auto");
  setWidget(node, "lowrank_oversample", 16);
  setWidget(node, "lowrank_niter", 2);
  node.setDirtyCanvas?.(true, true);
}

function applyCpuExactPatchPreset(node) {
  setWidget(node, "output_mode", "full_diff_patch");
  setWidget(node, "compute_device", "cpu");
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "rebase_lora_from_finetune.ui",

  getNodeMenuItems(node) {
    if (node?.comfyClass !== "RebaseLoRAFromFinetune") {
      return [];
    }

    return [
      {
        content: "Set save path from selected LoRA",
        callback: () => {
          const loraWidget = getWidget(node, "base_lora_name");
          const saveWidget = getWidget(node, "save_relpath");
          if (!saveWidget) return;
          saveWidget.value = `rebased/${stemFromFilename(loraWidget?.value)}__rebased`;
          node.setDirtyCanvas?.(true, true);
        },
      },
      {
        content: "Apply CUDA speed preset",
        callback: () => applyCudaSpeedPreset(node),
      },
      {
        content: "Apply CPU exact patch preset",
        callback: () => applyCpuExactPatchPreset(node),
      },
    ];
  },
});
