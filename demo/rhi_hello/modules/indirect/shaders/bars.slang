struct Varying {
  float4 position : SV_Position;
  float3 color : COLOR0;
};

Varying VSMain(RHI_INPUT(0, float2, pos), uint instance : SV_InstanceID) {
  Varying output;
  output.position = float4(pos.x, pos.y - 0.7 + instance * 0.2, 0, 1);
  float3 base = pos.x < 0 ? float3(0.15, 0.95, 0.85) : float3(1, 0.52, 0.18);
  output.color = base * (0.65 + instance * 0.05);
  return output;
}

float4 PSMain(Varying input) : SV_Target0 {
  return float4(input.color, 1);
}
