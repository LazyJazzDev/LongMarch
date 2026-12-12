RHI_TEXTURE2D(0, 0, float4, picture);
RHI_SAMPLER(0, 1, imageSampler);

struct Varying {
  float4 position : SV_Position;
  float2 uv : TEXCOORD0;
};

Varying VSMain(uint id : SV_VertexID) {
  Varying o;
  o.uv = float2((id << 1) & 2, id & 2);
  o.position = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
  return o;
}

float4 PSMain(Varying input) : SV_Target0 {
  // The sampler expands BC and applies the format's RGB transfer function.
  float4 color = picture.SampleLevel(imageSampler, input.uv, 0);
  uint2 tile = uint2(input.uv * 16);
  float background = ((tile.x ^ tile.y) & 1) ? 0.09 : 0.19;
  float3 linearRGB = saturate(lerp(background.xxx, color.rgb, color.a));
  // Default SDR swap chains in RHI have UNORM views, so encode once here.
  float3 encoded = select(linearRGB <= 0.0031308, linearRGB * 12.92, 1.055 * pow(linearRGB, 1.0 / 2.4) - 0.055);
  return float4(encoded, 1);
}
