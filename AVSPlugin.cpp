/*---------------------------------------------------------------------------------------
AviSynth+ interface of vcm.

The filters of this plugin are written against the VapourSynth API 4. This file implements
the part of that API the filters use on top of AviSynth+ (IScriptEnvironment, PClip,
PVideoFrame) and registers every function of the VapourSynth plugin under the same name
with the same parameters, so the filter code is shared by both hosts.

This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, version 3 of the License.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    A copy of the GNU General Public License is at
    see <http://www.gnu.org/licenses/>.
-----------------------------------------------------------------------------*/
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include <avisynth.h>
#include <VapourSynth4.h>

// The opaque VapourSynth types, defined for the AviSynth+ host.

struct VSCore {
	IScriptEnvironment *env;
};

struct VSFrameContext {
	IScriptEnvironment *env;
	std::string error;
};

struct VSNode {
	PClip clip;
	VSVideoInfo vi;
	IScriptEnvironment *env;
	std::atomic<int> refs;
};

namespace {
// One parameter of a registered function.
struct Param {
	std::string name;
	char type;      // c, i, f or s
	bool array;
	bool required;
};

// One registered function: VapourSynth name, argument callback and the parsed parameter list.
struct Function {
	std::string name;
	std::string avsSignature;
	std::vector<Param> params;
	VSPublicFunction create;
	void *userData;
};
}

struct VSMap {
	enum Kind { Args, Out, Props } kind;
	// Args: the values of one AviSynth+ call
	const Function *function = nullptr;
	const AVSValue *args = nullptr;
	IScriptEnvironment *env = nullptr;
	// Out: the result of the argument callback
	bool failed = false;
	std::string error;
	PClip clip;
	bool hasInt = false;
	int64_t intValue = 0;
	// Props: the properties of a frame
	AVSMap *props = nullptr;
	const AVSMap *propsRO = nullptr;
};

struct VSFrame {
	PVideoFrame frame;
	VSVideoFormat format;
	int width, height;
	IScriptEnvironment *env;
	VSMap props;
	std::atomic<int> refs;
};

namespace {

bool g_hasV8 = false;

const int kYuvPlanes[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
const int kRgbPlanes[3] = { PLANAR_R, PLANAR_G, PLANAR_B };

inline int planeId(const VSFrame *f, int plane) {
	return f->format.colorFamily == cfRGB ? kRgbPlanes[plane] : kYuvPlanes[plane];
}

// Fills a VapourSynth format from its components, returns false for formats VapourSynth does not have.
bool makeFormat(VSVideoFormat *f, int colorFamily, int sampleType, int bits, int ssw, int ssh) {
	if (colorFamily != cfGray && colorFamily != cfRGB && colorFamily != cfYUV)
		return false;
	if (sampleType == stInteger ? (bits < 8 || bits > 32) : (sampleType != stFloat || (bits != 16 && bits != 32)))
		return false;
	if (ssw < 0 || ssw > 4 || ssh < 0 || ssh > 4 || (colorFamily != cfYUV && (ssw || ssh)))
		return false;
	f->colorFamily = colorFamily;
	f->sampleType = sampleType;
	f->bitsPerSample = bits;
	f->bytesPerSample = bits <= 8 ? 1 : bits <= 16 ? 2 : 4;
	f->subSamplingW = ssw;
	f->subSamplingH = ssh;
	f->numPlanes = colorFamily == cfGray ? 1 : 3;
	return true;
}

// Maps a planar AviSynth+ clip format to the VapourSynth format, returns an error text for the others.
const char *formatFromAvs(const VideoInfo &vi, VSVideoFormat *f) {
	if (!vi.HasVideo())
		return "the clip has no video";
	if (!vi.IsPlanar())
		return "only planar formats are supported (convert YUY2 with ConvertToYV16 and packed RGB with ConvertToPlanarRGB)";
	if (vi.IsYUVA() || vi.IsPlanarRGBA())
		return "clips with an alpha plane are not supported (use RemoveAlphaPlane)";
	const int bits = vi.BitsPerComponent();
	const int sampleType = bits == 32 ? stFloat : stInteger;
	bool ok;
	if (vi.IsY())
		ok = makeFormat(f, cfGray, sampleType, bits, 0, 0);
	else if (vi.IsPlanarRGB())
		ok = makeFormat(f, cfRGB, sampleType, bits, 0, 0);
	else if (vi.IsYUV())
		ok = makeFormat(f, cfYUV, sampleType, bits, vi.GetPlaneWidthSubsampling(PLANAR_U), vi.GetPlaneHeightSubsampling(PLANAR_U));
	else
		ok = false;
	return ok ? nullptr : "unsupported clip format";
}

// Maps a VapourSynth format to the AviSynth+ pixel type, 0 when AviSynth+ has no such format.
int pixelTypeFromFormat(const VSVideoFormat &f) {
	int bitsFlag;
	if (f.sampleType == stFloat) {
		if (f.bitsPerSample != 32)
			return 0;
		bitsFlag = VideoInfo::CS_Sample_Bits_32;
	} else {
		switch (f.bitsPerSample) {
		case 8: bitsFlag = VideoInfo::CS_Sample_Bits_8; break;
		case 10: bitsFlag = VideoInfo::CS_Sample_Bits_10; break;
		case 12: bitsFlag = VideoInfo::CS_Sample_Bits_12; break;
		case 14: bitsFlag = VideoInfo::CS_Sample_Bits_14; break;
		case 16: bitsFlag = VideoInfo::CS_Sample_Bits_16; break;
		default: return 0;
		}
	}
	if (f.colorFamily == cfGray)
		return VideoInfo::CS_GENERIC_Y | bitsFlag;
	if (f.colorFamily == cfRGB)
		return VideoInfo::CS_GENERIC_RGBP | bitsFlag;
	if (f.colorFamily != cfYUV)
		return 0;
	if (f.subSamplingW == 0 && f.subSamplingH == 0)
		return VideoInfo::CS_GENERIC_YUV444 | bitsFlag;
	if (f.subSamplingW == 1 && f.subSamplingH == 0)
		return VideoInfo::CS_GENERIC_YUV422 | bitsFlag;
	if (f.subSamplingW == 1 && f.subSamplingH == 1)
		return VideoInfo::CS_GENERIC_YUV420 | bitsFlag;
	if (f.subSamplingW == 2 && f.subSamplingH == 0 && f.bitsPerSample == 8)
		return VideoInfo::CS_YV411;
	return 0;
}

VSFrame *wrapFrame(const PVideoFrame &frame, const VSVideoFormat &format, int width, int height, IScriptEnvironment *env) {
	VSFrame *f = new VSFrame;
	f->frame = frame;
	f->format = format;
	f->width = width;
	f->height = height;
	f->env = env;
	f->props.kind = VSMap::Props;
	f->props.env = env;
	f->refs = 1;
	return f;
}

VSFrame *newFrame(const VSVideoFormat &format, int width, int height, const VSFrame *propSrc, IScriptEnvironment *env) {
	VideoInfo vi = {};
	vi.width = width;
	vi.height = height;
	vi.pixel_type = pixelTypeFromFormat(format);
	vi.num_frames = 1;
	vi.fps_numerator = 25;
	vi.fps_denominator = 1;
	if (!vi.pixel_type)
		env->ThrowError("vcm: AviSynth+ has no frame format for this request");
	PVideoFrame frame = (g_hasV8 && propSrc) ? env->NewVideoFrameP(vi, &propSrc->frame) : env->NewVideoFrame(vi);
	return wrapFrame(frame, format, width, height, env);
}

VSNode *wrapClip(const PClip &clip, IScriptEnvironment *env) {
	const VideoInfo &avi = clip->GetVideoInfo();
	VSNode *node = new VSNode;
	node->clip = clip;
	node->env = env;
	node->refs = 1;
	std::memset(&node->vi, 0, sizeof(node->vi));
	const char *error = formatFromAvs(avi, &node->vi.format);
	if (error)
		env->ThrowError("vcm: %s", error);
	node->vi.fpsNum = avi.fps_numerator;
	node->vi.fpsDen = avi.fps_denominator;
	node->vi.width = avi.width;
	node->vi.height = avi.height;
	node->vi.numFrames = avi.num_frames;
	return node;
}

VSFrame *VS_CC apiCopyFrame(const VSFrame *f, VSCore *core) VS_NOEXCEPT;
void VS_CC apiFreeFrame(const VSFrame *f) VS_NOEXCEPT;

const VSFrame *fetchFrame(int n, VSNode *node, IScriptEnvironment *env) {
	if (n >= node->vi.numFrames)
		n = node->vi.numFrames - 1;
	if (n < 0)
		n = 0;
	PVideoFrame frame = node->clip->GetFrame(n, env);
	VSFrame *f = wrapFrame(frame, node->vi.format, node->vi.width, node->vi.height, env);
	// the filters take the stride from the clip format, like VapourSynth guarantees it: frames with another pitch are copied
	bool regular = true;
	for (int p = 0; p < f->format.numPlanes; p++) {
		const int id = planeId(f, p);
		regular = regular && frame->GetPitch(id) == ((frame->GetRowSize(id) + FRAME_ALIGN - 1) & ~(FRAME_ALIGN - 1));
	}
	if (!regular) {
		VSCore core = { env };
		VSFrame *copy = apiCopyFrame(f, &core);
		apiFreeFrame(f);
		f = copy;
	}
	return f;
}

// The clip a filter created with createVideoFilter.
class FilterClip : public IClip {
	VideoInfo vi;
	PClip first;
	VSFilterGetFrame getFrame;
	VSFilterFree freeFilter;
	void *instanceData;
	int filterMode;
	static const VSAPI *api();

public:
	FilterClip(const VSVideoInfo *vvi, VSFilterGetFrame getFrame_, VSFilterFree free_, int filterMode_, const VSFilterDependency *deps,
		int numDeps, void *instanceData_, IScriptEnvironment *env)
		: getFrame(getFrame_), freeFilter(free_), instanceData(instanceData_), filterMode(filterMode_) {
		std::memset(&vi, 0, sizeof(vi));
		if (numDeps > 0 && deps[0].source) {
			first = deps[0].source->clip;
			vi = first->GetVideoInfo();
		}
		vi.width = vvi->width;
		vi.height = vvi->height;
		vi.num_frames = vvi->numFrames;
		vi.pixel_type = pixelTypeFromFormat(vvi->format);
		if (vvi->fpsNum > 0 && vvi->fpsDen > 0)
			vi.SetFPS(static_cast<unsigned>(vvi->fpsNum), static_cast<unsigned>(vvi->fpsDen));
	}

	~FilterClip() {
		if (freeFilter) {
			VSCore core = { nullptr };
			freeFilter(instanceData, &core, api());
		}
	}

	bool validFormat() const { return vi.pixel_type != 0; }

	PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override {
		VSCore core = { env };
		VSFrameContext ctx;
		ctx.env = env;
		void *frameData = nullptr;
		const VSFrame *out = getFrame(n, arInitial, instanceData, &frameData, &ctx, &core, api());
		if (!out && ctx.error.empty())
			out = getFrame(n, arAllFramesReady, instanceData, &frameData, &ctx, &core, api());
		if (!out)
			env->ThrowError("vcm: %s", ctx.error.empty() ? "the filter returned no frame" : env->SaveString(ctx.error.c_str()));
		PVideoFrame frame = out->frame;
		api()->freeFrame(out);
		return frame;
	}

	bool __stdcall GetParity(int n) override { return first ? first->GetParity(n) : false; }

	void __stdcall GetAudio(void *buf, int64_t start, int64_t count, IScriptEnvironment *env) override {
		if (first)
			first->GetAudio(buf, start, count, env);
	}

	int __stdcall SetCacheHints(int cachehints, int frame_range) override {
		if (cachehints == CACHE_GET_MTMODE)
			return filterMode == fmParallel ? MT_NICE_FILTER : MT_SERIALIZED;
		return 0;
	}

	const VideoInfo &__stdcall GetVideoInfo() override { return vi; }
};

// Looks up a parameter of the running call by its VapourSynth name.
const AVSValue *findArg(const VSMap *map, const char *key, const Param **param = nullptr) {
	if (map->kind != VSMap::Args)
		return nullptr;
	const std::vector<Param> &params = map->function->params;
	for (size_t i = 0; i < params.size(); i++) {
		if (params[i].name == key) {
			if (param)
				*param = &params[i];
			return &(*map->args)[static_cast<int>(i)];
		}
	}
	return nullptr;
}

// Returns element index of an argument, sets *error like a VapourSynth map does (unset, wrong index, read with the function of another type).
const AVSValue *argElement(const VSMap *map, const char *key, char type, int index, int *error) {
	const Param *param = nullptr;
	const AVSValue *v = findArg(map, key, &param);
	int e = 0;
	if (!v || !v->Defined()) {
		e = peUnset;
		v = nullptr;
	} else if (param->type != type) {
		e = peType;
		v = nullptr;
	} else if (v->IsArray()) {
		if (index < 0 || index >= v->ArraySize()) {
			e = peIndex;
			v = nullptr;
		} else {
			v = &(*v)[index];
		}
	} else if (index != 0) {
		e = peIndex;
		v = nullptr;
	}
	if (error)
		*error = e;
	return v;
}

void VS_CC apiCreateVideoFilter(VSMap *out, const char *name, const VSVideoInfo *vi, VSFilterGetFrame getFrame, VSFilterFree free,
	int filterMode, const VSFilterDependency *dependencies, int numDeps, void *instanceData, VSCore *core) VS_NOEXCEPT {
	FilterClip *clip = new FilterClip(vi, getFrame, free, filterMode, dependencies, numDeps, instanceData, core->env);
	out->clip = clip;
	if (!clip->validFormat()) {
		out->failed = true;
		out->error = std::string(name) + ": AviSynth+ has no clip format for the output of this filter";
	}
}

void VS_CC apiFreeNode(VSNode *node) VS_NOEXCEPT {
	if (node && --node->refs == 0)
		delete node;
}

VSNode *VS_CC apiAddNodeRef(VSNode *node) VS_NOEXCEPT {
	++node->refs;
	return node;
}

const VSVideoInfo *VS_CC apiGetVideoInfo(VSNode *node) VS_NOEXCEPT {
	return &node->vi;
}

VSFrame *VS_CC apiNewVideoFrame(const VSVideoFormat *format, int width, int height, const VSFrame *propSrc, VSCore *core) VS_NOEXCEPT {
	return newFrame(*format, width, height, propSrc, core->env);
}

void VS_CC apiFreeFrame(const VSFrame *f) VS_NOEXCEPT {
	if (f && --const_cast<VSFrame *>(f)->refs == 0)
		delete f;
}

const VSFrame *VS_CC apiAddFrameRef(const VSFrame *f) VS_NOEXCEPT {
	++const_cast<VSFrame *>(f)->refs;
	return f;
}

VSFrame *VS_CC apiCopyFrame(const VSFrame *f, VSCore *core) VS_NOEXCEPT {
	IScriptEnvironment *env = core->env;
	VSFrame *dst = newFrame(f->format, f->width, f->height, f, env);
	for (int p = 0; p < f->format.numPlanes; p++) {
		const int id = planeId(f, p);
		env->BitBlt(dst->frame->GetWritePtr(id), dst->frame->GetPitch(id), f->frame->GetReadPtr(id), f->frame->GetPitch(id),
			f->frame->GetRowSize(id), f->frame->GetHeight(id));
	}
	return dst;
}

const VSMap *VS_CC apiGetFramePropertiesRO(const VSFrame *f) VS_NOEXCEPT {
	VSFrame *frame = const_cast<VSFrame *>(f);
	frame->props.propsRO = g_hasV8 ? f->env->getFramePropsRO(f->frame) : nullptr;
	frame->props.props = nullptr;
	return &frame->props;
}

VSMap *VS_CC apiGetFramePropertiesRW(VSFrame *f) VS_NOEXCEPT {
	f->props.props = g_hasV8 ? f->env->getFramePropsRW(f->frame) : nullptr;
	f->props.propsRO = f->props.props;
	return &f->props;
}

ptrdiff_t VS_CC apiGetStride(const VSFrame *f, int plane) VS_NOEXCEPT {
	return f->frame->GetPitch(planeId(f, plane));
}

const uint8_t *VS_CC apiGetReadPtr(const VSFrame *f, int plane) VS_NOEXCEPT {
	return f->frame->GetReadPtr(planeId(f, plane));
}

uint8_t *VS_CC apiGetWritePtr(VSFrame *f, int plane) VS_NOEXCEPT {
	return f->frame->GetWritePtr(planeId(f, plane));
}

const VSVideoFormat *VS_CC apiGetVideoFrameFormat(const VSFrame *f) VS_NOEXCEPT {
	return &f->format;
}

int VS_CC apiGetFrameWidth(const VSFrame *f, int plane) VS_NOEXCEPT {
	return f->frame->GetRowSize(planeId(f, plane)) / f->format.bytesPerSample;
}

int VS_CC apiGetFrameHeight(const VSFrame *f, int plane) VS_NOEXCEPT {
	return f->frame->GetHeight(planeId(f, plane));
}

int VS_CC apiQueryVideoFormat(VSVideoFormat *format, int colorFamily, int sampleType, int bitsPerSample, int subSamplingW,
	int subSamplingH, VSCore *) VS_NOEXCEPT {
	return makeFormat(format, colorFamily, sampleType, bitsPerSample, subSamplingW, subSamplingH) ? 1 : 0;
}

int VS_CC apiGetVideoFormatByID(VSVideoFormat *format, uint32_t id, VSCore *) VS_NOEXCEPT {
	return makeFormat(format, (id >> 28) & 0xF, (id >> 24) & 0xF, (id >> 16) & 0xFF, (id >> 8) & 0xFF, id & 0xFF) ? 1 : 0;
}

const VSFrame *VS_CC apiGetFrame(int n, VSNode *node, char *errorMsg, int bufSize) VS_NOEXCEPT {
	return fetchFrame(n, node, node->env);
}

const VSFrame *VS_CC apiGetFrameFilter(int n, VSNode *node, VSFrameContext *frameCtx) VS_NOEXCEPT {
	return fetchFrame(n, node, frameCtx->env);
}

void VS_CC apiRequestFrameFilter(int, VSNode *, VSFrameContext *) VS_NOEXCEPT {
}

void VS_CC apiReleaseFrameEarly(VSNode *, int, VSFrameContext *) VS_NOEXCEPT {
}

void VS_CC apiSetFilterError(const char *errorMessage, VSFrameContext *frameCtx) VS_NOEXCEPT {
	frameCtx->error = errorMessage ? errorMessage : "error";
}

void VS_CC apiMapSetError(VSMap *map, const char *errorMessage) VS_NOEXCEPT {
	map->failed = true;
	map->error = errorMessage ? errorMessage : "error";
}

const char *VS_CC apiMapGetError(const VSMap *map) VS_NOEXCEPT {
	return map->failed ? map->error.c_str() : nullptr;
}

int VS_CC apiMapNumElements(const VSMap *map, const char *key) VS_NOEXCEPT {
	const AVSValue *v = findArg(map, key);
	if (!v || !v->Defined())
		return -1;
	return v->IsArray() ? v->ArraySize() : 1;
}

int64_t VS_CC apiMapGetInt(const VSMap *map, const char *key, int index, int *error) VS_NOEXCEPT {
	if (map->kind == VSMap::Props) {
		int e = 1;
		const int64_t r = map->propsRO ? map->env->propGetInt(map->propsRO, key, index, &e) : 0;
		if (error)
			*error = e ? peUnset : 0;
		return e ? 0 : r;
	}
	const AVSValue *v = argElement(map, key, 'i', index, error);
	return v ? v->AsInt() : 0;
}

int VS_CC apiMapGetIntSaturated(const VSMap *map, const char *key, int index, int *error) VS_NOEXCEPT {
	const int64_t v = apiMapGetInt(map, key, index, error);
	return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : static_cast<int>(v);
}

int VS_CC apiMapSetInt(VSMap *map, const char *key, int64_t i, int append) VS_NOEXCEPT {
	if (map->kind == VSMap::Props) {
		if (!map->props)
			return 1;
		return map->env->propSetInt(map->props, key, i, append == maAppend ? PROPAPPENDMODE_APPEND : PROPAPPENDMODE_REPLACE);
	}
	if (map->kind == VSMap::Out) {
		map->hasInt = true;
		map->intValue = i;
		return 0;
	}
	return 1;
}

double VS_CC apiMapGetFloat(const VSMap *map, const char *key, int index, int *error) VS_NOEXCEPT {
	if (map->kind == VSMap::Props) {
		int e = 1;
		const double r = map->propsRO ? map->env->propGetFloat(map->propsRO, key, index, &e) : 0;
		if (error)
			*error = e ? peUnset : 0;
		return e ? 0 : r;
	}
	const AVSValue *v = argElement(map, key, 'f', index, error);
	return v ? v->AsFloat() : 0;
}

float VS_CC apiMapGetFloatSaturated(const VSMap *map, const char *key, int index, int *error) VS_NOEXCEPT {
	return static_cast<float>(apiMapGetFloat(map, key, index, error));
}

const char *VS_CC apiMapGetData(const VSMap *map, const char *key, int index, int *error) VS_NOEXCEPT {
	const AVSValue *v = argElement(map, key, 's', index, error);
	return v ? v->AsString() : nullptr;
}

int VS_CC apiMapGetDataSize(const VSMap *map, const char *key, int index, int *error) VS_NOEXCEPT {
	const char *s = apiMapGetData(map, key, index, error);
	return s ? static_cast<int>(std::strlen(s)) : 0;
}

VSNode *VS_CC apiMapGetNode(const VSMap *map, const char *key, int index, int *error) VS_NOEXCEPT {
	const AVSValue *v = argElement(map, key, 'c', index, error);
	return v ? wrapClip(v->AsClip(), map->env) : nullptr;
}

int VS_CC apiGetAPIVersion(void) VS_NOEXCEPT {
	return VAPOURSYNTH_API_VERSION;
}

void VS_CC apiLogMessage(int, const char *, VSCore *) VS_NOEXCEPT {
}

// The VapourSynth API table as far as the filters of this plugin need it.
VSAPI makeApi() {
	VSAPI a;
	std::memset(&a, 0, sizeof(a));
	a.createVideoFilter = apiCreateVideoFilter;
	a.freeNode = apiFreeNode;
	a.addNodeRef = apiAddNodeRef;
	a.getVideoInfo = apiGetVideoInfo;
	a.newVideoFrame = apiNewVideoFrame;
	a.freeFrame = apiFreeFrame;
	a.addFrameRef = apiAddFrameRef;
	a.copyFrame = apiCopyFrame;
	a.getFramePropertiesRO = apiGetFramePropertiesRO;
	a.getFramePropertiesRW = apiGetFramePropertiesRW;
	a.getStride = apiGetStride;
	a.getReadPtr = apiGetReadPtr;
	a.getWritePtr = apiGetWritePtr;
	a.getVideoFrameFormat = apiGetVideoFrameFormat;
	a.getFrameWidth = apiGetFrameWidth;
	a.getFrameHeight = apiGetFrameHeight;
	a.queryVideoFormat = apiQueryVideoFormat;
	a.getVideoFormatByID = apiGetVideoFormatByID;
	a.getFrame = apiGetFrame;
	a.getFrameFilter = apiGetFrameFilter;
	a.requestFrameFilter = apiRequestFrameFilter;
	a.releaseFrameEarly = apiReleaseFrameEarly;
	a.setFilterError = apiSetFilterError;
	a.mapSetError = apiMapSetError;
	a.mapGetError = apiMapGetError;
	a.mapNumElements = apiMapNumElements;
	a.mapGetInt = apiMapGetInt;
	a.mapGetIntSaturated = apiMapGetIntSaturated;
	a.mapSetInt = apiMapSetInt;
	a.mapGetFloat = apiMapGetFloat;
	a.mapGetFloatSaturated = apiMapGetFloatSaturated;
	a.mapGetData = apiMapGetData;
	a.mapGetDataSize = apiMapGetDataSize;
	a.mapGetNode = apiMapGetNode;
	a.getAPIVersion = apiGetAPIVersion;
	a.logMessage = apiLogMessage;
	return a;
}

const VSAPI *theApi() {
	static const VSAPI a = makeApi();
	return &a;
}

const VSAPI *FilterClip::api() {
	return theApi();
}

std::deque<Function> g_functions;

int VS_CC collectConfig(const char *, const char *, const char *, int, int, int, VSPlugin *) VS_NOEXCEPT {
	return 1;
}

// Parses a VapourSynth argument string ("clip:vnode;ksize:int:opt;") into parameters and the AviSynth+ signature.
int VS_CC collectFunction(const char *name, const char *args, const char *, VSPublicFunction argsFunc, void *functionData,
	VSPlugin *) VS_NOEXCEPT {
	Function fn;
	fn.name = name;
	fn.create = argsFunc;
	fn.userData = functionData;
	const std::string s(args);
	size_t pos = 0;
	while (pos < s.size()) {
		size_t end = s.find(';', pos);
		if (end == std::string::npos)
			end = s.size();
		const std::string item = s.substr(pos, end - pos);
		pos = end + 1;
		if (item.empty())
			continue;
		const size_t c1 = item.find(':');
		if (c1 == std::string::npos)
			return 0;
		const size_t c2 = item.find(':', c1 + 1);
		std::string type = item.substr(c1 + 1, c2 == std::string::npos ? std::string::npos : c2 - c1 - 1);
		Param p;
		p.name = item.substr(0, c1);
		p.required = c2 == std::string::npos || item.substr(c2 + 1) != "opt";
		p.array = type.size() > 2 && type.compare(type.size() - 2, 2, "[]") == 0;
		if (p.array)
			type.resize(type.size() - 2);
		if (type == "vnode")
			p.type = 'c';
		else if (type == "int")
			p.type = 'i';
		else if (type == "float")
			p.type = 'f';
		else if (type == "data")
			p.type = 's';
		else
			return 0;
		// every parameter is named, so it can be given by position or by name like in VapourSynth
		fn.avsSignature += "[" + p.name + "]" + p.type;
		if (p.array)
			fn.avsSignature += "*";
		fn.params.push_back(p);
	}
	g_functions.push_back(fn);
	return 1;
}

// Runs the VapourSynth argument callback of a function with the values of an AviSynth+ call.
AVSValue __cdecl avsCreate(AVSValue args, void *userData, IScriptEnvironment *env) {
	const Function *fn = static_cast<const Function *>(userData);
	const int count = static_cast<int>(fn->params.size());
	std::vector<AVSValue> values(count);
	for (int i = 0; i < count; i++)
		values[i] = args[i];

	// a leading required clip that was not given: the implicit last becomes the first clip and the clips before the gap move up
	int clips = 0;
	while (clips < count && fn->params[clips].type == 'c' && fn->params[clips].required && !fn->params[clips].array)
		clips++;
	int gap = 0;
	while (gap < clips && values[gap].Defined())
		gap++;
	if (gap < clips) {
		AVSValue last;
		try {
			last = env->GetVar("last");
		} catch (const IScriptEnvironment::NotFound &) {
		}
		if (last.IsClip()) {
			for (int i = gap; i > 0; i--)
				values[i] = values[i - 1];
			values[0] = last;
		}
	}

	for (int i = 0; i < count; i++) {
		const Param &p = fn->params[i];
		if (p.required && !values[i].Defined())
			env->ThrowError("%s: argument %s is required", fn->name.c_str(), p.name.c_str());
		if (p.type == 'c' && values[i].Defined()) {
			VSVideoFormat f;
			const char *error = formatFromAvs(values[i].AsClip()->GetVideoInfo(), &f);
			if (error)
				env->ThrowError("%s: %s", fn->name.c_str(), error);
		}
	}

	const AVSValue all(values.data(), count);
	VSMap in;
	in.kind = VSMap::Args;
	in.function = fn;
	in.args = &all;
	in.env = env;
	VSMap out;
	out.kind = VSMap::Out;
	out.env = env;
	VSCore core = { env };
	fn->create(&in, &out, fn->userData, &core, theApi());
	if (out.failed) {
		out.clip = nullptr;
		env->ThrowError("%s", env->SaveString(out.error.c_str()));
	}
	if (out.clip)
		return out.clip;
	if (out.hasInt)
		return static_cast<int>(out.intValue);
	env->ThrowError("%s: no result", fn->name.c_str());
	return AVSValue();
}

}

#ifdef _WIN32
#define VCM_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define VCM_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage *AVS_linkage = nullptr;

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi);

VCM_AVS_EXPORT const char *__stdcall AvisynthPluginInit3(IScriptEnvironment *env, const AVS_Linkage *const vectors) {
	AVS_linkage = vectors;
	try {
		env->CheckVersion(8);
		g_hasV8 = true;
	} catch (const AvisynthError &) {
		g_hasV8 = false;
	}
	if (g_functions.empty()) {
		// the VapourSynth entry point lists the functions; a collecting plugin API turns them into AviSynth+ functions
		VSPLUGINAPI collector;
		collector.getAPIVersion = apiGetAPIVersion;
		collector.configPlugin = collectConfig;
		collector.registerFunction = collectFunction;
		VapourSynthPluginInit2(nullptr, &collector);
	}
	for (const Function &fn : g_functions)
		env->AddFunction(fn.name.c_str(), fn.avsSignature.c_str(), avsCreate, const_cast<Function *>(&fn));
	return "vcm " VCM_VERSION;
}
