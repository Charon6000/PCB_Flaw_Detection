import Image from "next/image";

export default function ResultContainer({ results = [], selectedFiles = [], handleTryAgain }) {
    const labelMap = {
        mouse_bite: "Mouse bite",
        spur: "Spur",
        missing_hole: "Missing hole",
        short: "Short",
        opencircut: "Open circuit",
        spurious_copper: "Spurious copper",
    };

    return (
        <div>
            <div className="w-full flex justify-center items-center pt-15 pb-10">
                <div className="space-y-6">
                    {selectedFiles.map((spec, index) => {

                        const fileName = spec.name;
                        const src = URL.createObjectURL(spec);

                        const matches = results.filter((r) => r && r.file_name === fileName);

                        return (
                            <article
                                key={`${fileName}-${index}`}
                                className="flex flex-col mx-10 sm:flex-row items-stretch bg-white rounded-2xl shadow-sm overflow-hidden border border-gray-100"
                                aria-labelledby={`photo-${index}-title`}
                            >
                                <div className="sm:w-1/3 flex-shrink-0 bg-gray-50 object-contain grid ">
                                    {src ? (
                                        <Image
                                            src={src}
                                            height={0}
                                            width={0}
                                            alt={fileName}
                                            className="w-full h-full sm:h-full md:h-full object-cover bg-white rounded"
                                        />
                                    ) : (
                                        <div className="w-full h-48 sm:h-56 md:h-48 grid place-items-center text-xs text-gray-400">
                                            No image
                                        </div>
                                    )}
                                </div>

                                <div className="p-4 flex-1 flex flex-col justify-between">
                                    <div>
                                        <h3 id={`photo-${index}-title`} className="text-sm font-medium text-gray-800 truncate">
                                            {fileName}
                                        </h3>

                                        <p className="mt-2 text-xs text-gray-500">Inspection results</p>

                                        <div className="mt-3 grid gap-3">
                                            {matches.length === 0 ? (
                                                <div className="p-3 rounded-lg border border-dashed border-gray-200 text-xs text-gray-500">
                                                    No results for this file
                                                </div>
                                            ) : (
                                                matches.map((it, mi) => (
                                                    <div
                                                        key={`res-${index}-${mi}`}
                                                        className="p-3 rounded-lg border border-gray-100 bg-gray-50"
                                                    >
                                                        <div className="flex items-center justify-between">
                                                            <div className="text-xs text-gray-600">Result #{mi + 1}</div>
                                                            <div className="text-xs text-gray-500">{it.file_name}</div>
                                                        </div>

                                                        <div className="mt-2 grid grid-cols-2 sm:grid-cols-3 gap-2">
                                                            {Object.keys(labelMap).map((k) => {
                                                                const value = (it && it[k]) ?? 0;
                                                                const has = Number(value) > 0;

                                                                return (
                                                                    <div
                                                                        key={k}
                                                                        className={`flex items-center gap-2 p-2 rounded-lg border transition-all duration-150 ${has ? "bg-red-50 border-red-200" : "bg-green-50 border-green-100"
                                                                            }`}
                                                                        title={`${labelMap[k]}: ${value}`}
                                                                    >
                                                                        <span
                                                                            className={`inline-flex h-6 w-6 items-center justify-center rounded-full text-xs font-semibold ${has ? "bg-red-200 text-red-800" : "bg-green-200 text-green-800"
                                                                                }`}
                                                                        >
                                                                            {value}
                                                                        </span>
                                                                        <span className="text-xs text-gray-700">{labelMap[k]}</span>
                                                                    </div>
                                                                );
                                                            })}
                                                        </div>

                                                        <div className="mt-3 flex items-center justify-between">
                                                            <div className="text-xs text-gray-500">{summaryText(it)}</div>
                                                            <div className="flex items-center gap-2">
                                                                <button
                                                                    type="button"
                                                                    className="text-xs px-3 py-1 rounded-lg border border-gray-200 hover:shadow-sm"
                                                                >
                                                                    View
                                                                </button>
                                                            </div>
                                                        </div>
                                                    </div>
                                                ))
                                            )}
                                        </div>
                                    </div>
                                </div>
                            </article>
                        );
                    })}
                </div>
            </div>
            <div className="text-center mb-10">
                <button
                    className="py-3 w-50 bg-[blue] text-white rounded-lg text-center align-middle hover:bg-blue-700 transition-colors"
                    onClick={handleTryAgain}>
                    More
                </button>
            </div>
        </div>
    );
}

function summaryText(it) {
    const defects = Object.entries(it || {}).filter(([k, v]) => {
        console.log(k);
        
        if (k == "file_name") return false;
        return Number(v) > 0;
    });

    if (defects.length === 0) return "No defects detected";

    return `${defects.length} defect${defects.length > 1 ? "s" : ""}`;
}