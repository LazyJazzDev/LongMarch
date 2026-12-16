#include "grassland/rhi/rhi_command_context.h"

namespace grassland::rhi {
ICommandContext::~ICommandContext() = default;

bool ICommandContext::CmdClearImage(IImage *image, const ClearValue &value) {
  return CmdClearImage(ImageView{image}, value);
}
}  // namespace grassland::rhi
