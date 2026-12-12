struct Animation {
  float seconds;
  float aspect;
  float2 padding;
};

RHI_TEXTURECUBE(0, 0, float4, environment);
RHI_TEXTURE2DARRAY(0, 1, float4, plates);
RHI_TEXTURE3D(0, 2, float4, volume);
RHI_SAMPLER(0, 3, linearSampler);
RHI_UNIFORM(0, 4, Animation, animation);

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
  float column = input.uv.x * 3;
  float2 p = (float2(frac(column), input.uv.y) - 0.5) * 2.3;
  p *= float2(max(1.0, animation.aspect), max(1.0, 1.0 / animation.aspect));
  float r2 = dot(p, p);
  if (r2 > 1.0)
    return float4(0.034, 0.052, 0.088, 1);
  float t = animation.seconds;
  if (column < 1) {
    float3 n = float3(p.x, -p.y, sqrt(1.0 - r2));
    float3 d = reflect(float3(0, 0, -1), n);
    d.xz = d.xz * cos(t) + float2(d.z, -d.x) * sin(t);
    return environment.SampleLevel(linearSampler, d, 0);
  }
  float2 uv = p * 0.5 + 0.5;
  float layer = 2.5 + 2.5 * sin(t);
  if (column < 2)
    return plates.SampleLevel(linearSampler, float3(uv, floor(layer + 0.5)), 0);
  return volume.SampleLevel(linearSampler, float3(uv, (layer + 0.5) / 6.0), 0);
}
