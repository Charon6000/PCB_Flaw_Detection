"use client";

import { useState } from "react";
import Image from "next/image";

const labelMap = {
    mouse_bite: "Mouse bite",
    spur: "Spur",
    missing_hole: "Missing hole",
    short: "Short",
    opencircut: "Open circuit",
    spurious_copper: "Spurious copper",
};

// Podgląd zdjęcia z przełącznikiem: oryginał / mapa Grad-CAM (obraz przychodzi z backendu jako data URL).
// Oryginał jest zamontowany cały czas, a mapa leży na nim jako nakładka pokazywana przez opacity.
// Dzięki temu przełączanie nigdy nie podmienia ani nie przeładowuje zdjęcia oryginalnego.
function PhotoPreview({ file, gradcam, gradcamClass }) {
    const [view, setView] = useState("original");
    // Adres blob tworzymy raz i nie unieważniamy go (revokeObjectURL w efekcie psuje obraz w trybie
    // deweloperskim, bo React uruchamia efekty dwa razy). Przeglądarka zwalnia go przy zamknięciu strony.
    const [originalSrc] = useState(() => URL.createObjectURL(file));

    const showGradcam = view === "gradcam" && Boolean(gradcam);

    return (
        <div className="sm:w-1/3 flex-shrink-0 bg-gray-50 flex flex-col">
            <div className="relative flex-1 min-h-48">
                <Image
                    src={originalSrc}
                    height={0}
                    width={0}
                    alt={file.name}
                    className="w-full h-full object-cover bg-white"
                />
                {gradcam && (
                    <Image
                        src={gradcam}
                        height={0}
                        width={0}
                        loading="eager"
                        alt={`Grad-CAM: ${file.name}`}
                        aria-hidden={!showGradcam}
                        className={`absolute inset-0 w-full h-full object-cover bg-white transition-opacity duration-150 ${showGradcam ? "opacity-100" : "opacity-0 pointer-events-none"}`}
                    />
                )}
            </div>

            {gradcam && (
                <div className="p-2 border-t border-gray-100 bg-white">
                    <div className="flex rounded-lg overflow-hidden border border-gray-200 text-xs" role="group" aria-label="Image view">
                        {[["original", "Original"], ["gradcam", "Grad-CAM"]].map(([key, label]) => (
                            <button
                                key={key}
                                type="button"
                                onClick={() => setView(key)}
                                aria-pressed={view === key}
                                className={`flex-1 py-1 transition-colors ${view === key ? "bg-blue-600 text-white" : "bg-white text-gray-600 hover:bg-gray-50"}`}
                            >
                                {label}
                            </button>
                        ))}
                    </div>
                    {showGradcam && (
                        <p className="mt-2 text-[11px] leading-tight text-gray-500">
                            Red areas influenced the model most
                            {gradcamClass && labelMap[gradcamClass] ? <> for <b>{labelMap[gradcamClass]}</b></> : null}.
                        </p>
                    )}
                </div>
            )}
        </div>
    );
}

export default function ResultContainer({ results = [], selectedFiles = [], modelName = "", handleTryAgain }) {

    return (
        <div>
            <div className="w-full flex justify-center items-center pt-15 pb-10">
                <div className="space-y-6">
                    {selectedFiles.map((spec, index) => {

                        const fileName = spec.name;

                        const matches = results.filter((r) => r && r.file_name === fileName);

                        return (
                            <article
                                key={`${fileName}-${index}`}
                                className="flex flex-col mx-10 sm:flex-row items-stretch bg-white rounded-2xl shadow-sm overflow-hidden border border-gray-100"
                                aria-labelledby={`photo-${index}-title`}
                            >
                                <PhotoPreview file={spec} gradcam={matches[0]?.gradcam} gradcamClass={matches[0]?.gradcam_class} />

                                <div className="p-4 flex-1 flex flex-col justify-between">
                                    <div>
                                        <h3 id={`photo-${index}-title`} className="text-sm font-medium text-gray-800 truncate">
                                            {fileName}
                                        </h3>

                                        <p className="mt-2 text-xs text-gray-500">
                                            Inspection results{modelName ? <> &middot; Model: <b>{modelName}</b></> : null}
                                        </p>

                                        <div className="mt-3 grid gap-3">
                                            {matches.length === 0 ? (
                                                <div className="p-3 rounded-lg border border-dashed border-gray-200 text-xs text-gray-500">
                                                    No results for this file
                                                </div>
                                            ) : (
                                                matches.map((it, mi) => it.error ? (
                                                    <div
                                                        key={`err-${index}-${mi}`}
                                                        role="alert"
                                                        className="p-3 rounded-lg border border-red-200 bg-red-50 text-xs text-red-700"
                                                    >
                                                        Could not classify this file: {it.error}
                                                    </div>
                                                ) : (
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
                                                                const has = k === topClass(it);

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

// Klasa o najwyższym prawdopodobieństwie (dla Grad-CAM backend podaje ją w gradcam_class).
function topClass(it) {
    if (it?.gradcam_class && it.gradcam_class in labelMap) return it.gradcam_class;
    return Object.keys(labelMap).reduce((best, k) => (Number(it?.[k] ?? 0) > Number(it?.[best] ?? 0) ? k : best), "mouse_bite");
}

function summaryText(it) {
    const top = topClass(it);
    return `Most likely: ${labelMap[top]} (${Math.round(Number(it?.[top] ?? 0) * 100)}%)`;
}
