RHI_RW_STRUCTURED_BUFFER(0, 0, uint, words);

// words[0] contains the frame's animation step. Each group owns a different record.
[numthreads(1, 1, 1)] void Generate(uint3 group
                                    : SV_GroupID) {
  uint count = words[0];
  if (group.x == 0) {
    // DrawIndirectArgs
    words[1] = 3;
    words[2] = count;
    words[3] = 1;
    words[4] = 0;
  } else {
    // DrawIndexedIndirectArgs
    words[5] = 6;
    words[6] = 9 - count;
    words[7] = 1;
    words[8] = asuint(-1);
    words[9] = 0;
  }
}
