#ifndef FILLPLANEWITHVALUE_V_C_MOHAN
#define FILLPLANEWITHVALUE_V_C_MOHAN

template <typename finc>
void fillPlaneWithVal(finc * dp, int pitch, int wd, int ht, finc val);

template <typename finc>
void fillPlaneWithVal(finc * dp, int pitch, int wd, int ht, finc val)
{
	for (int h = 0; h < ht; h++)
	{
		for (int w = 0; w < wd; w++)
		{
			dp[w] = val;
		}

		dp += pitch;
	}
}
// Gives every sample of a new frame the fill colour of its plane; col holds one value of the sample type per plane.
static void fillFrameWithColor(VSFrame* dst, const VSVideoFormat* fi, const unsigned char* col, const VSAPI* vsapi)
{
	for (int p = 0; p < fi->numPlanes; p++)
	{
		uint8_t* dp = vsapi->getWritePtr(dst, p);
		int pitch = (int)(vsapi->getStride(dst, p) / fi->bytesPerSample);
		int wd = vsapi->getFrameWidth(dst, p);
		int ht = vsapi->getFrameHeight(dst, p);

		if (fi->bytesPerSample == 1)
			fillPlaneWithVal(dp, pitch, wd, ht, col[p]);
		else if (fi->bytesPerSample == 2)
			fillPlaneWithVal((uint16_t*)dp, pitch, wd, ht, *((const uint16_t*)col + p));
		else
			fillPlaneWithVal((float*)dp, pitch, wd, ht, *((const float*)col + p));
	}
}
#endif